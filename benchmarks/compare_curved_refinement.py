"""Replay two installed curved adaptive quadrature releases on a common clock."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import compare_curved_quadrature as curve
from compare_nexde import _versions, emit, verify_wheel


HERE = Path(__file__).resolve()
PROTOCOL = HERE.with_name("curved-quadrature") / "DIRECTIONAL_PROTOCOL.md"
CASES = (*curve.CASES, "annulus-angle")
SEEDS = (108451, 108469, 108481)
METHODS = ("adaptive", "adaptive-dev25", *curve.METHODS[1:])
TARGETS = {**curve.THRESHOLDS, "annulus-angle": .008}
ANGLE, ANGLE_RATE = .85, 110.
REFERENCE_VERSION, CANDIDATE_VERSION = "0.9.4.dev25", "0.9.4.dev26"
BASE_PROBLEM = curve.problem


def _scaled_bessel(order, rate):
    term = math.exp(-rate) * (.5*rate)**order
    total = term
    for j in range(1, 257):
        term *= (.5*rate)**2 / (j*(j+order))
        total += term
    return total


@lru_cache(maxsize=2)
def _annulus_projection(case):
    inner = curve.INNER

    def radial_moment(power):
        return 2*(1-inner**(power+2)) / ((power+2)*(1-inner**2))

    moment = radial_moment(2)
    if case == "annulus-peak":
        mean, slope = curve.annulus_reference()
        rate, center = 2*curve.PEAK_RATE, curve.PEAK_CENTER
        scale = math.sqrt(rate)
        sq_mean = .5*math.sqrt(math.pi/rate) * (
            math.erf(scale*(1-center)) - math.erf(scale*(inner**2-center))) / (1-inner**2)
        sq_moment = center*sq_mean + (math.exp(-rate*(inner**2-center)**2) -
                                      math.exp(-rate*(1-center)**2)) / (2*rate*(1-inner**2))
        square = sq_mean + .045*sq_moment
        slope_x, slope_y = slope, 0.
    else:
        mean = _scaled_bessel(0, ANGLE_RATE) * (1 + .4*moment)
        slope = _scaled_bessel(1, ANGLE_RATE) * (radial_moment(1) + .4*radial_moment(3)) / (.5*moment)
        slope_x, slope_y = slope*math.cos(ANGLE), slope*math.sin(ANGLE)
        square = _scaled_bessel(0, 2*ANGLE_RATE) * (1 + .8*moment + .16*radial_moment(4))
    minimum = square - mean*mean - .5*moment*(slope_x*slope_x + slope_y*slope_y)
    return mean, slope_x, slope_y, minimum


def problem(case, method, seed, clock):
    if case != "annulus-angle":
        return BASE_PROBLEM(case, method, seed, clock)
    raw = BASE_PROBLEM("annulus-peak", method, seed, clock)
    mean, sx, sy, _ = _annulus_projection(case)
    direction = f"({math.cos(ANGLE)}*x+{math.sin(ANGLE)}*y)/(x*x+y*y)**.5"
    raw["equations"] = f"u-(1+.4*(x*x+y*y))*exp({ANGLE_RATE}*({direction}-1))"
    raw["reference"] = f"{mean}+{sx}*x+{sy}*y"
    if method != "adaptive":
        raw["train_generator"]["shape"].reverse()
    return raw


def independent_check(case, model):
    import numpy as np

    nodes, weights = np.polynomial.legendre.leggauss(192)
    lower = 0. if case == "ellipsoid-poisson" else curve.INNER**2
    q = (lower + .5*(nodes+1)*(1-lower))[:, None]
    radius = np.sqrt(q)
    angles = 2*np.pi*(np.arange(257)+.5)/257
    x, y = radius*np.cos(angles), radius*np.sin(angles)
    boundary_error = None
    if case == "ellipsoid-poisson":
        a, b = 1.25, .75
        x, y = a*x, b*y
        exact = (1-q)*(1+.3*q)
        weight, bias = model.host_parameters()
        dw, db = weight.item() - .3, bias.item() - 1.
        # Laplacian of (1-q)*(db+dw*q), the error in the fitted polynomial.
        residual = (dw-db-2*dw*q)*(2/a**2 + 2/b**2) - 8*dw*(x*x/a**4 + y*y/b**4)
        loss_limit = 1e-7
        theta = 2*np.pi*np.arange(79)/79
        boundary_error = float(np.abs(model.predict(np.column_stack((a*np.cos(theta), b*np.sin(theta))))).max())
    else:
        mean, sx, sy, minimum = _annulus_projection(case)
        exact = mean + sx*x + sy*y
        loss_limit = minimum + 1e-6
    points = np.column_stack((x.ravel(), y.ravel()))
    values = model.predict(points)[:, 0].astype(np.float64).reshape(x.shape)
    if case == "annulus-peak":
        residual = values - (1+.3*x)*np.exp(-curve.PEAK_RATE*(q-curve.PEAK_CENTER)**2)
    elif case == "annulus-angle":
        residual = values - (1+.4*q)*np.exp(ANGLE_RATE*(np.cos(angles-ANGLE)-1))
    mass = weights/(2*len(angles))
    relative_l2 = float(np.sqrt((mass @ np.square(values-exact).sum(axis=1)) /
                                (mass @ np.square(np.broadcast_to(exact, x.shape)).sum(axis=1))))
    loss = float(mass @ np.square(residual).sum(axis=1))
    return relative_l2, loss, {"independent_loss_limit": loss_limit, "boundary_max": boundary_error}


def worker(args):
    checks = {}

    def validate(case, model):
        error, loss, details = independent_check(case, model)
        checks.update(details)
        return error, loss

    def report(row):
        boundary = checks["boundary_max"]
        qualifies = (row["target_met"] and row["independent_loss"] <= checks["independent_loss_limit"]
                     and (boundary is None or boundary <= 8e-7))
        emit({**row, **checks, "field_target_met": row["target_met"], "target_met": qualifies})

    # Reuse the clock hooks from the original replay with this protocol's references.
    curve.problem, curve.independent_check, curve.emit, curve.THRESHOLDS = problem, validate, report, TARGETS
    curve.worker(args)


def _check_install(python, wheel):
    command = [python, str(HERE), "--verify-wheel", str(wheel.resolve())]
    return json.loads(subprocess.check_output(command, text=True, timeout=20.))


def _trial(python, device, case, seed, clock, method, env):
    optimizer = "adaptive" if method == "adaptive-dev25" else method
    command = [python, str(HERE), "--worker", "--device", device, "--case", case,
               "--seed", str(seed), "--clock", clock, "--method", optimizer]
    started = perf_counter()
    try:
        result = subprocess.run([*command, "--started", repr(started)], capture_output=True, text=True,
                                check=True, timeout=120., env=env)
        row = json.loads(result.stdout)
        dtype = "float64" if device.startswith("cpu") else "float32"
        if row["dtype"] != dtype:
            raise ValueError(f"requested dtype {dtype}, observed {row['dtype']}")
        return row
    except (subprocess.SubprocessError, ValueError) as error:
        stderr = getattr(error, "stderr", None) or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return {"status": "error", "reason": str(error), "stderr": stderr[-2000:]}


def run(args):
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("select one physical CUDA GPU")
    current = _check_install(sys.executable, args.wheel)
    previous = _check_install(args.baseline_python, args.baseline_wheel)
    if (current["version"] != CANDIDATE_VERSION or previous["version"] != REFERENCE_VERSION
            or current["dependency_versions"] != previous["dependency_versions"]
            or current["python"] != previous["python"]):
        raise ValueError("expected dev25 and dev26 with matching dependencies and Python")
    emit({"kind": "metadata", "device": args.device, "host": platform.platform(),
          "seeds": SEEDS, "cases": CASES, "methods": METHODS, "clocks": curve.CLOCKS,
          "field_targets": TARGETS, "steps": curve.STEPS, "candidate": current, "baseline": previous,
          "python_import_cache": "empty bytecode prefix with writes disabled",
          "driver_sha256": sha256(HERE.read_bytes()).hexdigest(),
          "clock_sha256": sha256(Path(curve.__file__).read_bytes()).hexdigest(),
          "protocol_sha256": sha256(PROTOCOL.read_bytes()).hexdigest()})
    trials = errors = 0
    with TemporaryDirectory(prefix="nexde-empty-pycache-") as cache:
        env = {**os.environ, "PYTHONPYCACHEPREFIX": cache, "PYTHONDONTWRITEBYTECODE": "1"}
        for clock in curve.CLOCKS:
            methods = METHODS if clock == "fixed-work" else (*METHODS, "fixed-readout")
            for i, case in enumerate(CASES):
                for j, seed in enumerate(SEEDS):
                    offset = (i+j) % len(methods)
                    rotation = methods[offset:] + methods[:offset]
                    for method in rotation if j % 2 == 0 else reversed(rotation):
                        python = args.baseline_python if method == "adaptive-dev25" else sys.executable
                        row = _trial(python, args.device, case, seed, clock, method, env)
                        emit({"kind": "result", "case": case, "seed": seed, "method": method, "clock": clock, **row})
                        trials += 1
                        errors += int(row["status"] == "error")
        if any(Path(cache).iterdir()):
            raise RuntimeError("the benchmark populated its empty Python bytecode cache")
    emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cpu-xla", "metal", "cuda-mlx"))
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--baseline-python")
    parser.add_argument("--baseline-wheel", type=Path)
    parser.add_argument("--verify-wheel", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--clock", choices=curve.CLOCKS, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=(*curve.METHODS, "fixed-readout"), help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify_wheel:
        versions = _versions(("nexde", "numpy", "cloudpickle", "mlx", "jax", "jaxlib", "scipy"))
        emit({"version": versions.pop("nexde"), "dependency_versions": versions,
              "python": platform.python_version(), "wheel": args.verify_wheel.name,
              "sha256": verify_wheel(args.verify_wheel)})
        return 0
    if args.worker:
        worker(args)
        return 0
    if not all((args.device, args.wheel, args.baseline_python, args.baseline_wheel)):
        parser.error("supply the device and the installed candidate and baseline wheels")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
