"""Compare adaptive and fixed Gauss quadrature on independent Gaussian projections."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from compare_nexde import _versions, emit, verify_wheel
from matched_targets import host_peak


CASES = {"peaked-1d-residual": ((.37,), 850., 300),
         "localized-2d-residual": ((.31, .68), 150., 1400)}
SEEDS = (98317, 98327, 98341)
ORDERS = (7, 13, 25, 49, 97)
DEFAULT_ORDERS = ORDERS[:3]
STEPS = 50
TARGET = .008
METHODS = ("adaptive", *(f"fixed-{order}" for order in ORDERS))


def gaussian_projection(center, rate):
    import numpy as np

    scale = math.sqrt(rate)
    area = np.array([.5*math.sqrt(math.pi/rate)*(math.erf(scale*(1-v)) + math.erf(scale*v))
                     for v in center])
    mean = float(area.prod())
    first = [v*a + (math.exp(-rate*v*v) - math.exp(-rate*(1-v)**2))/(2*rate) for v, a in zip(center, area)]
    slopes = 12*mean*(np.array(first)/area-.5)
    return mean, slopes


def worker(args):
    import numpy as np

    from nexde import AdaptiveQuadrature, GaussLegendre, solver_nd
    from nexde.sampling import _grid_points

    center, rate, budget = CASES[args.case]
    axes = ("x", "y")[:len(center)]
    variance = "+".join(f"({axis}-{where})**2" for axis, where in zip(axes, center))
    mean, slopes = gaussian_projection(center, rate)
    expression = f"{mean}+" + "+".join(f"({slope})*({axis}-.5)" for slope, axis in zip(slopes, axes))
    order = 5 if args.method == "adaptive" else int(args.method.split("-")[1])
    training = {"optimizer": "lbfgs", "hidden": [], "seed": args.seed,
                "steps": STEPS, "accuracy_target": TARGET}
    if args.method == "adaptive":
        training.update(adaptive_every=10, adaptive_quadrature=AdaptiveQuadrature(
            rtol=.001, atol=1e-8, max_points=budget))
    solver = solver_nd(dict.fromkeys(axes, (0., 1.)), f"u-exp(-{rate}*({variance}))",
                       reference=expression, train_generator=GaussLegendre((order,)*len(axes)),
                       validation_generator=GaussLegendre((11,)*len(axes)), training=training)
    peak = lambda: None
    if args.device in ("metal", "cuda-mlx"):
        import mlx.core as mx
        selected = mx.Device(mx.gpu, 0)
        if not mx.is_available(selected):
            raise RuntimeError(f"the requested {args.device} runtime did not open the GPU")
        mx.reset_peak_memory()
        peak = mx.get_peak_memory
    fit = solver.fit(device=args.device)
    points = np.random.default_rng(args.seed+10007).uniform(0., 1., (337, len(axes)))
    dtype = "float64" if args.device == "cpu" else "float32"
    predicted = fit.predict(points)[:, 0]
    if str(predicted.dtype) != dtype or fit.report["device"] != args.device:
        raise RuntimeError("adaptive benchmark device or dtype mismatch")
    expected = mean + (points-.5) @ slopes
    error = float(np.linalg.norm(predicted-expected) / np.linalg.norm(expected))
    z, w = np.polynomial.legendre.leggauss(64)
    nodes = _grid_points([(z+1)/2]*len(axes))
    weights = np.prod(_grid_points([w/2]*len(axes)), axis=1)
    residual = fit.predict(nodes)[:, 0] - np.exp(-rate*np.square(nodes-center).sum(axis=1))
    independent_loss = float(weights @ np.square(residual))
    refreshed = fit.report.get("adaptation", {}).get("quadrature", {}).get("last_refresh")
    emit({"status": "ok", "dtype": dtype, "total_s": perf_counter()-args.started,
          "training_s": fit.report["training_seconds"], "final_training_loss": fit.report["final_training_loss"],
          "independent_loss": independent_loss, "field_relative_l2": error, "target_met": error <= TARGET,
          "training_nodes": len(fit.trainer.terms[0].points), "last_refresh": refreshed,
          "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": peak()})


def run(args):
    path = Path(__file__).resolve()
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        raise ValueError("select one physical CUDA GPU")
    methods = ("adaptive", *(f"fixed-{order}" for order in args.orders))
    emit({"kind": "metadata", "device": args.device, "cases": list(CASES), "seeds": SEEDS,
          "methods": methods, "steps": STEPS, "field_target": TARGET, "wheel": args.wheel.name,
          "wheel_sha256": verify_wheel(args.wheel), "inputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
          "versions": _versions(("nexde", "numpy", "mlx")), "scope": "fresh installed-wheel solver comparison"})
    count = errors = 0
    for i, case in enumerate(CASES):
        for j, seed in enumerate(SEEDS):
            offset = (i+j) % len(methods)
            order = methods[offset:]+methods[:offset]
            if j % 2:
                order = order[::-1]
            for method in order:
                program = [sys.executable, str(path), "--worker", "--device", args.device, "--method", method,
                           "--case", case, "--seed", str(seed)]
                start = perf_counter()
                try:
                    child = subprocess.run([*program, "--started", repr(start)], capture_output=True,
                                           text=True, timeout=120., check=True)
                    result = json.loads(child.stdout)
                except (subprocess.SubprocessError, ValueError) as error:
                    errors += 1
                    result = {"status": "error", "reason": str(error),
                              "stderr": (getattr(error, "stderr", None) or "")[-3000:]}
                count += 1
                emit({"kind": "result", "case": case, "method": method, "seed": seed,
                      "process_wall_s": perf_counter()-start, **result})
    emit({"kind": "complete", "trials": count, "errors": errors})
    return int(errors != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "metal", "cuda-mlx"))
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--orders", type=int, nargs="+", choices=ORDERS, default=DEFAULT_ORDERS,
                        help="fixed Gauss orders to compare with adaptive quadrature")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return 0
    if args.wheel is None:
        parser.error("supply the installed wheel")
    if len(set(args.orders)) != len(args.orders):
        parser.error("supply each fixed order once")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
