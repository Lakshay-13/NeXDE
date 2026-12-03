"""Compare adaptive and fixed readout by work budget and held-out accuracy."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import compare_curved_quadrature as clocks
import compare_curved_refinement as reference
from compare_nexde import _versions, emit, verify_wheel


HERE = Path(__file__).resolve()
PROTOCOL = HERE.with_name("adaptive-readout") / "PROTOCOL.md"
CASES = (*reference.CASES, "annulus-time")
SEEDS = (108631, 108637, 108649)
READOUT_STEPS = 4
FIXED = ("fixed-7", "fixed-17", "fixed-49")
METHODS = {"fixed-work": ("adaptive-readout", *FIXED),
           "target": ("adaptive-readout", "adaptive-lbfgs", *FIXED)}
TARGETS = {case: 5e-5 if case == "ellipsoid-poisson" else .001 for case in CASES}


def _radial_moment(power):
    scale = math.sqrt(power*clocks.PEAK_RATE)
    low, center = clocks.INNER**2, clocks.PEAK_CENTER
    area = math.erf(scale*(1-center)) - math.erf(scale*(low-center))
    return math.sqrt(math.pi)*area / (2*scale*(1-low))


def problem(case, method, seed, clock):
    is_adaptive = method.startswith("adaptive")
    base = "annulus-peak" if case == "annulus-time" else case
    raw = reference.problem(base, "adaptive" if is_adaptive else method, seed, clock)
    training = raw["training"]
    training["accuracy_target"] = TARGETS[case]
    if method != "adaptive-lbfgs":
        training.update(optimizer="readout", steps=READOUT_STEPS, record_every=1)
        if is_adaptive:
            training["adaptive_every"] = 1
    if case == "annulus-time":
        mean = _radial_moment(1)
        raw["coordinates"]["t"] = [0., 1.]
        raw["geometry"]["axes"] = ["x", "y"]
        raw["equations"] = (f"u-(1+.7*t)*exp(-{clocks.PEAK_RATE}*"
                            f"(x*x+y*y-{clocks.PEAK_CENTER})**2)")
        raw["reference"] = f"{mean}*(1+.7*t)"
        raw["train_generator"]["shape"].append(5)
        raw["validation_generator"]["shape"].append(7)
        if is_adaptive:
            training["adaptive_quadrature"]["max_points"] = 9000
    return raw


def independent_check(case, model):
    if case != "annulus-time":
        return reference.independent_check(case, model)
    import numpy as np

    nodes, weights = np.polynomial.legendre.leggauss(192)
    times, time_weights = np.polynomial.legendre.leggauss(8)
    t = (times[None, None, :]+1)/2
    q = clocks.INNER**2 + (nodes[:, None, None]+1)*(1-clocks.INNER**2)/2
    angle = 2*np.pi*(np.arange(257)+.5)/257
    x, y = np.sqrt(q)*np.cos(angle[None, :, None]), np.sqrt(q)*np.sin(angle[None, :, None])
    points = np.column_stack([axis.ravel() for axis in np.broadcast_arrays(x, y, t)])
    model_field = model.predict(points)[:, 0].astype(np.float64).reshape(len(nodes), len(angle), len(times))
    mean = _radial_moment(1)
    field = mean*(1+.7*t)
    forcing = (1+.7*t)*np.exp(-clocks.PEAK_RATE*(q-clocks.PEAK_CENTER)**2)
    measure = weights[:, None, None]*time_weights[None, None, :]/(4*len(angle))
    error = np.sqrt(np.sum(measure*np.square(model_field-field)) /
                    np.sum(measure*np.square(np.broadcast_to(field, model_field.shape))))
    loss = np.sum(measure*np.square(model_field-forcing))
    optimum = (_radial_moment(2)-mean*mean)*(1+.7+.49/3)
    return float(error), float(loss), {"independent_loss_limit": optimum+1e-6, "boundary_max": None}


def worker(args):
    observed = {}

    def validate(case, model):
        error, loss, details = independent_check(case, model)
        observed.update(details)
        return error, loss

    def report(row):
        boundary = observed["boundary_max"]
        qualifies = (row["target_met"] and row["independent_loss"] <= observed["independent_loss_limit"]
                     and (boundary is None or boundary <= 8e-7))
        warm = row["warm_optimizer_s"] if row["warm_updates"] else None
        emit({**row, **observed, "field_target_met": row["target_met"], "target_met": qualifies,
              "warm_optimizer_s": warm})

    clocks.problem, clocks.independent_check, clocks.emit, clocks.THRESHOLDS = problem, validate, report, TARGETS
    clocks.worker(args)


def trial(args, case, seed, clock, method, env):
    command = [sys.executable, str(HERE), "--worker", "--device", args.device, "--case", case,
               "--seed", str(seed), "--clock", clock, "--method", method]
    started = perf_counter()
    try:
        result = subprocess.run([*command, "--started", repr(started)], capture_output=True, text=True,
                                check=True, timeout=100., env=env)
        row = json.loads(result.stdout)
        requested = "float64" if args.device.startswith("cpu") else "float32"
        if row["dtype"] != requested:
            raise ValueError(f"expected {requested}, observed {row['dtype']}")
        return row
    except (subprocess.SubprocessError, ValueError) as error:
        stderr = getattr(error, "stderr", None) or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return {"status": "error", "reason": str(error), "stderr": stderr[-2000:]}


def run(args):
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("select one physical CUDA GPU")
    emit({"kind": "metadata", "device": args.device, "cases": CASES, "seeds": SEEDS,
          "field_targets": TARGETS, "methods": METHODS, "readout_steps": READOUT_STEPS,
          "wheel_sha256": verify_wheel(args.wheel), "wheel": args.wheel.name,
          "sources": {path.name: sha256(path.read_bytes()).hexdigest() for path in
                      (HERE, PROTOCOL, Path(reference.__file__), Path(clocks.__file__))},
          "versions": _versions(("nexde", "mlx", "numpy", "jax", "jaxlib")),
          "python_import_cache": "empty bytecode prefix with writes disabled"})
    trials = errors = 0
    with TemporaryDirectory(prefix="nexde-empty-pycache-") as cache:
        env = {**os.environ, "PYTHONPYCACHEPREFIX": cache, "PYTHONDONTWRITEBYTECODE": "1"}
        for clock, methods in METHODS.items():
            for i, case in enumerate(CASES):
                for j, seed in enumerate(SEEDS):
                    offset = (i+j) % len(methods)
                    ordered = methods[offset:] + methods[:offset]
                    for method in ordered if j % 2 == 0 else reversed(ordered):
                        row = trial(args, case, seed, clock, method, env)
                        emit({"kind": "result", "case": case, "seed": seed, "clock": clock, "method": method, **row})
                        trials += 1
                        errors += int(row["status"] == "error")
        if any(Path(cache).iterdir()):
            raise RuntimeError("the benchmark populated its empty Python bytecode cache")
    emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cpu-xla", "metal", "cuda-mlx"), required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--clock", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS["target"], help=argparse.SUPPRESS)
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
