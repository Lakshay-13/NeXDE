"""Time adaptive and fixed volume quadrature at matched held-out accuracy."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from compare_nexde import _versions, emit, verify_wheel
from matched_targets import host_peak


CASES = ("ellipsoid-poisson", "annulus-peak")
SEEDS = (108311, 108323, 108329)
FIXED = (7, 17, 49)
METHODS = ("adaptive", *(f"fixed-{order}" for order in FIXED))
CLOCKS = ("fixed-work", "target")
STEPS, CHECK_EVERY = 40, 5
THRESHOLDS = {"ellipsoid-poisson": 5e-5, "annulus-peak": .008}
PEAK_CENTER, PEAK_RATE, INNER = .64, 1700., .45


def annulus_reference():
    lower = INNER**2
    scale = math.sqrt(PEAK_RATE)
    mean = .5*math.sqrt(math.pi/PEAK_RATE)*(
        math.erf(scale*(1-PEAK_CENTER)) - math.erf(scale*(lower-PEAK_CENTER))) / (1-lower)
    moment = PEAK_CENTER*mean + (math.exp(-PEAK_RATE*(lower-PEAK_CENTER)**2)
                                - math.exp(-PEAK_RATE*(1-PEAK_CENTER)**2)) / (2*PEAK_RATE*(1-lower))
    return mean, .3*moment / (.5*(1+lower))


def problem(case, method, seed, clock):
    from nexde import example

    if case == "ellipsoid-poisson":
        raw = example(case)
    else:
        mean, slope = annulus_reference()
        forcing = f"(1+.3*x)*exp(-{PEAK_RATE}*(x*x+y*y-{PEAK_CENTER})**2)"
        raw = {"version": 1, "coordinates": {"x": [-1., 1.], "y": [-1., 1.]},
               "geometry": {"type": "difference", "left": {"type": "ball", "center": [0., 0.], "radius": 1.},
                            "right": {"type": "ball", "center": [0., 0.], "radius": INNER}},
               "equations": f"u-{forcing}", "reference": f"{mean}+{slope}*x",
               "train_generator": {"type": "gauss_legendre", "shape": [7, 13]},
               "validation_generator": {"type": "gauss_legendre", "shape": [19, 23]},
               "training": {"hidden": [], "adaptive_quadrature": {"rtol": .001, "max_points": 1800}}}
    settings = raw["training"]
    settings.update(optimizer="lbfgs", steps=STEPS, seed=seed, record_every=CHECK_EVERY,
                    accuracy_target=THRESHOLDS[case], stop_on_target=(clock == "target"))
    if method == "adaptive":
        settings["adaptive_every"] = 10
    else:
        order = 49 if method == "fixed-readout" else int(method.split("-")[1])
        raw["train_generator"] = {"type": "gauss_legendre", "shape": [order, min(17, order+4)]}
        for key in ("adaptive_every", "adaptive_quadrature"):
            settings.pop(key, None)
        if method == "fixed-readout":
            settings["optimizer"] = "readout"
    return raw


def independent_check(case, model):
    import numpy as np
    from nexde import Problem, residual_values

    nodes, weights = np.polynomial.legendre.leggauss(192)
    lower = INNER**2 if case == "annulus-peak" else 0.
    r = np.sqrt(lower + .5*(nodes+1)*(1-lower))[:, None]
    angles = 2*np.pi*(np.arange(257)+.5)/257
    x, y = r*np.cos(angles), r*np.sin(angles)
    if case == "ellipsoid-poisson":
        x, y = 1.25*x, .75*y
        expected = (1-r*r)*(1+.3*r*r) + np.zeros_like(x)
    else:
        mean, slope = annulus_reference()
        expected = mean + slope*x
    points = np.column_stack((x.ravel(), y.ravel()))
    probability = np.broadcast_to(weights[:, None]/(2*len(angles)), x.shape).ravel()
    values = model.predict(points)[:, 0].astype(np.float64)
    parsed = Problem.from_dict(problem(case, "fixed-7", SEEDS[0], "fixed-work"))
    residual, = residual_values(model, points, parsed.equations)
    loss = float(probability @ (residual.astype(np.float64)**2))
    relative_l2 = float(np.sqrt((probability @ (values-expected.ravel())**2) /
                                (probability @ expected.ravel()**2)))
    return relative_l2, loss


def worker(args):
    from nexde import Trainer, solve

    # Synchronize completed updates and track the first one after each objective rebuild.
    step, advance, replace = Trainer.step, Trainer._advance_lbfgs, Trainer.replace_terms
    warm = []
    first = True

    def timed(trainer, function, *args, **kwargs):
        nonlocal first
        start = perf_counter()
        answer = function(trainer, *args, **kwargs)
        trainer.backend.synchronize()
        elapsed = perf_counter() - start
        if not first:
            warm.append(elapsed)
        first = False
        return answer

    def measured_step(trainer, *args, **kwargs):
        if trainer.optimizer == "readout":
            return timed(trainer, step, *args, **kwargs)
        return step(trainer, *args, **kwargs)

    def measured_lbfgs(trainer, evaluation=None):
        return timed(trainer, advance, evaluation)

    def reset(trainer, terms):
        nonlocal first
        first = True
        return replace(trainer, terms)

    Trainer.step, Trainer._advance_lbfgs, Trainer.replace_terms = measured_step, measured_lbfgs, reset
    gpu_peak = lambda: None
    if args.device in ("metal", "cuda-mlx"):
        import mlx.core as mx
        mx.reset_peak_memory()
        gpu_peak = mx.get_peak_memory
    fitted = solve(problem(args.case, args.method, args.seed, args.clock), device=args.device)
    if fitted.report["device"] != args.device:
        raise RuntimeError("requested benchmark device differs from the fitted device")
    fresh = perf_counter() - args.started
    error, loss = independent_check(args.case, fitted.model)
    emit({"status": "ok", "total_s": fresh, "warm_optimizer_s": sum(warm), "warm_updates": len(warm),
          "validated_total_s": perf_counter()-args.started,
          "field_relative_l2": error, "target_met": error <= THRESHOLDS[args.case], "independent_loss": loss,
          "final_training_loss": fitted.report["final_training_loss"], "updates": fitted.report["iterations"],
          "training_nodes": len(fitted.trainer.terms[0].points), "dtype": fitted.report["dtype"],
          "quadrature": fitted.report.get("adaptation", {}).get("quadrature", {}).get("last_refresh"),
          "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": gpu_peak()})


def run(args):
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("select one physical CUDA GPU")
    driver = Path(__file__).resolve()
    emit({"kind": "metadata", "device": args.device, "seeds": SEEDS, "cases": CASES, "methods": METHODS,
          "clocks": CLOCKS, "steps": STEPS, "field_targets": THRESHOLDS, "wheel": args.wheel.name,
          "wheel_sha256": verify_wheel(args.wheel), "driver_sha256": sha256(driver.read_bytes()).hexdigest(),
          "versions": _versions(("nexde", "numpy", "mlx", "jax"))})
    count = errors = 0
    for clock in CLOCKS:
        methods = METHODS if clock == "fixed-work" else (*METHODS, "fixed-readout")
        for i, case in enumerate(CASES):
            for j, seed in enumerate(SEEDS):
                offset = (i+j) % len(methods)
                ordered = methods[offset:] + methods[:offset]
                for method in ordered if j % 2 == 0 else reversed(ordered):
                    command = [sys.executable, str(driver), "--worker", "--device", args.device, "--case", case,
                               "--method", method, "--clock", clock, "--seed", str(seed)]
                    then = perf_counter()
                    try:
                        result = subprocess.run([*command, "--started", repr(then)], capture_output=True,
                                                text=True, check=True, timeout=120.)
                        row = json.loads(result.stdout)
                    except (subprocess.SubprocessError, ValueError) as error:
                        stderr = getattr(error, "stderr", None) or ""
                        if isinstance(stderr, bytes):
                            stderr = stderr.decode(errors="replace")
                        row = {"status": "error", "reason": str(error), "stderr": stderr[-2000:]}
                        errors += 1
                    emit({"kind": "result", "case": case, "seed": seed, "method": method, "clock": clock, **row})
                    count += 1
    emit({"kind": "complete", "trials": count, "errors": errors})
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cpu-xla", "metal", "cuda-mlx"), required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=(*METHODS, "fixed-readout"), help=argparse.SUPPRESS)
    parser.add_argument("--clock", choices=CLOCKS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return 0
    if args.wheel is None:
        parser.error("supply the installed wheel")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
