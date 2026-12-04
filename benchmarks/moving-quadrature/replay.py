"""Time two moving-domain problems against fixed physical quadrature controls."""

import argparse
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_nexde import _versions, emit, verify_wheel  # noqa: E402
from matched_targets import host_peak  # noqa: E402


HERE = Path(__file__).resolve()
HEAT_PROBLEM = HERE.parents[2] / "src/nexde/data/moving-quadrature.json"
CASES = ("moving-heat", "time-localized-projection")
SEEDS = (111101, 111109, 111119)
METHODS = ("adaptive", "fixed-compact", "fixed-fine", "manual-fine")
CLOCKS = ("fixed-work", "target")
COMPACT = {"moving-heat": (10, 9), "time-localized-projection": (24, 5)}
FINE = {"moving-heat": (72, 48), "time-localized-projection": (97, 4)}
TARGET = {"moving-heat": .0002, "time-localized-projection": .008}
STEPS, CHECK_EVERY = 40, 5
CENTER, RATE, SLOPE = .582, 4200., .3


@cache
def gauss(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return .5*(nodes+1.), .5*weights


def interval(time, case):
    if case == "moving-heat":
        return .2*time, 1. + .5*time
    return -1. - time, 2.*(1. + time)


def chart(case, orders):
    time, time_weights = gauss(orders[0])
    space, space_weights = gauss(orders[1])
    left, width = interval(time, case)
    physical = left[:, None] + width[:, None]*space
    points = np.column_stack((np.repeat(time, len(space)), physical.ravel()))
    weights = np.outer(time_weights*width, space_weights).ravel()
    return points, weights / weights.sum()


@cache
def normal_equations():
    time, weights = gauss(256)
    _, width = interval(time, "time-localized-projection")
    mass = weights*width / np.dot(weights, width)
    second_moment = width*width / 12.
    peak = np.exp(-RATE*(time - CENTER)**2)
    constant = mass @ peak
    diagonal = mass @ second_moment
    linear = SLOPE * (mass @ (second_moment*peak)) / diagonal
    squared = mass @ (peak*peak*(1. + SLOPE*SLOPE*second_moment))
    return constant, linear, squared - constant*constant - diagonal*linear*linear


def cloud(points, weights):
    from nexde import PointCloud

    return PointCloud(points, weights=weights)


def problem(case, method, seed, clock):
    if case == "moving-heat":
        raw = json.loads(HEAT_PROBLEM.read_text())
        initial = raw["conditions"][0]
        x, weight = gauss(9)
        initial["train_generator"] = cloud(np.column_stack((np.zeros(9), x)), weight)
        x, weight = gauss(11)
        initial["validation_generator"] = cloud(np.column_stack((np.zeros(11), x)), weight)
    else:
        constant, linear, _ = normal_equations()
        raw = {"version": 1, "coordinates": {"t": [0., 1.], "x": [-2., 2.]},
               "geometry": {"type": "moving", "time": "t", "matrix": [["1+t"]],
                            "reference": {"type": "box", "bounds": [[-1., 1.]]}},
               "equations": f"u-(1+{SLOPE}*x)*exp(-{RATE}*(t-{CENTER})**2)",
               "reference": f"{constant}+{linear}*x", "features": "x",
               "training": {"hidden": [], "adaptive_quadrature": {"rtol": .001, "max_points": 1300}}}
    settings = raw["training"]
    settings.update(optimizer="lbfgs", steps=STEPS, seed=seed, record_every=CHECK_EVERY,
                    accuracy_target=TARGET[case], stop_on_target=(clock == "target"))
    orders = COMPACT[case] if method in ("adaptive", "fixed-compact") else FINE[case]
    raw["train_generator"] = (cloud(*chart(case, orders)) if method == "manual-fine"
                              else {"type": "gauss_legendre", "shape": list(orders)})
    raw["validation_generator"] = cloud(*chart(case, (131, 9)))
    settings["interior"] = orders[0]*orders[1]
    settings["validation"] = 131*9
    if method == "adaptive":
        settings["adaptive_every"] = 10
    else:
        settings.pop("adaptive_every", None)
        settings.pop("adaptive_quadrature", None)
    return raw


def independent_check(case, model):
    points, weight = chart(case, (193, 13))
    time, x = points.T
    prediction = model.predict(points)[:, 0].astype(np.float64)
    if case == "moving-heat":
        left, width = interval(time, case)
        truth = (x-left)*(left+width-x)
        a, b = model.host_parameters()[0][:, 0].astype(np.float64)
        c = float(model.host_parameters()[1][0])
        field = a*time + b*x + c - 1.
        dfactor_dt, dfactor_dx = -.2 + .9*x - .28*time, 1. + .9*time - 2.*x
        residual = (dfactor_dt + 2.)*field + a*truth - 2.*b*dfactor_dx
        sites, initial = gauss(23)
        initial_error = (b*sites + c - 1.)*sites*(1.-sites)
        condition_loss = 10.*np.dot(initial, initial_error**2)
        limit = 1e-7
    else:
        constant, linear, minimum = normal_equations()
        truth = constant + linear*x
        residual = prediction - (1.+SLOPE*x)*np.exp(-RATE*(time-CENTER)**2)
        condition_loss = 0.
        limit = minimum + 1e-6
    error = float(np.sqrt((weight @ (prediction-truth)**2) / (weight @ truth**2)))
    return error, float(weight @ residual**2 + condition_loss), limit


def worker(args):
    from nexde import Trainer, solve
    from nexde._lbfgs import LBFGS

    advance, replace, update = Trainer._advance_lbfgs, Trainer.replace_terms, LBFGS.advance
    intervals, warm = [], []
    accepted = 0
    first = True

    def track_acceptance(optimizer, state, lr, evaluation=None):
        nonlocal accepted
        result = update(optimizer, state, lr, evaluation)
        accepted += int(result[0] is not state)
        return result

    def time_iteration(trainer, evaluation=None):
        nonlocal first
        start = perf_counter()
        result = advance(trainer, evaluation)
        trainer.backend.synchronize()
        elapsed = perf_counter() - start
        intervals.append(elapsed)
        if not first:
            warm.append(elapsed)
        first = False
        return result

    def reset(trainer, terms):
        nonlocal first
        first = True
        return replace(trainer, terms)

    Trainer._advance_lbfgs, Trainer.replace_terms, LBFGS.advance = time_iteration, reset, track_acceptance
    gpu_peak = lambda: None
    if args.device in ("metal", "cuda-mlx"):
        import mlx.core as mx
        mx.reset_peak_memory()
        gpu_peak = mx.get_peak_memory
    fitted = solve(problem(args.case, args.method, args.seed, args.clock), device=args.device)
    fresh = perf_counter() - args.started
    trained = fitted.report
    precision = "float64" if args.device.startswith("cpu") else "float32"
    if trained["device"] != args.device or trained["dtype"] != precision:
        raise RuntimeError("the fitted device or precision differs from the requested route")
    if not 0 < len(warm) <= len(intervals) == trained["iterations"] <= STEPS:
        raise RuntimeError("the observed and reported optimizer iteration counts differ")
    if args.clock == "fixed-work" and len(intervals) != STEPS:
        raise RuntimeError("the fixed-work arm ended before the optimizer budget")
    error, loss, limit = independent_check(args.case, fitted.model)
    field_pass = error <= TARGET[args.case]
    emit({"status": "ok", "total_s": fresh, "validated_total_s": perf_counter()-args.started,
          "optimizer_s": sum(intervals), "warm_optimizer_s": sum(warm), "warm_updates": len(warm),
          "seconds_per_warm_iteration": sum(warm)/len(warm), "observed_iterations": len(intervals),
          "accepted_steps": accepted, "updates": trained["iterations"], "dtype": precision,
          "field_relative_l2": error, "field_target_met": field_pass,
          "independent_loss": loss, "independent_loss_limit": float(limit),
          "target_met": field_pass and loss <= float(limit), "final_training_loss": trained["final_training_loss"],
          "training_nodes": len(fitted.trainer.terms[0].points),
          "quadrature": trained.get("adaptation", {}).get("quadrature", {}).get("last_refresh"),
          "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": gpu_peak()})


def install_record(wheel):
    return {"wheel": wheel.name, "sha256": verify_wheel(wheel), "python": platform.python_version(),
            "versions": _versions(("nexde", "numpy", "cloudpickle", "mlx", "jax", "jaxlib"))}


def trial(python, case, method, seed, device, clock, env):
    command = [python, str(HERE), "--worker", "--device", device, "--case", case,
               "--method", method, "--clock", clock, "--seed", str(seed)]
    started = perf_counter()
    try:
        run = subprocess.run([*command, "--started", repr(started)], text=True, check=True,
                             capture_output=True, env=env, timeout=120)
        return json.loads(run.stdout)
    except (subprocess.SubprocessError, ValueError) as error:
        stderr = getattr(error, "stderr", None) or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        return {"status": "error", "reason": str(error), "stderr": stderr[-1800:]}


def run(args):
    current = install_record(args.wheel)
    check = [args.baseline_python, str(HERE), "--verify-wheel", str(args.baseline_wheel.resolve())]
    baseline = json.loads(subprocess.check_output(check, text=True, timeout=20))
    if (current["versions"]["nexde"] != "0.9.4.dev29" or baseline["versions"]["nexde"] != "0.9.4.dev28"
            or current["python"] != baseline["python"]
            or any(current["versions"][name] != baseline["versions"][name] for name in current["versions"]
                   if name != "nexde")):
        raise ValueError("use dev29 and dev28 wheels with the same Python and dependencies")
    sources = (HERE, HERE.with_name("PROTOCOL.md"), HEAT_PROBLEM, HERE.parents[1] / "matched_targets.py")
    emit({"kind": "metadata", "device": args.device, "platform": platform.platform(), "seeds": SEEDS,
          "cases": CASES, "methods": METHODS, "clocks": CLOCKS, "steps": STEPS,
          "field_targets": TARGET, "candidate": current, "baseline": baseline,
          "inputs_sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in sources}})
    count = errors = 0
    with TemporaryDirectory(prefix="nexde-moving-empty-cache-") as cache_dir:
        env = {**os.environ, "PYTHONPYCACHEPREFIX": cache_dir, "PYTHONDONTWRITEBYTECODE": "1"}
        for clock in CLOCKS:
            for i, case in enumerate(CASES):
                for j, seed in enumerate(SEEDS):
                    offset = (i+j) % len(METHODS)
                    order = METHODS[offset:] + METHODS[:offset]
                    for method in order if j % 2 == 0 else reversed(order):
                        python = args.baseline_python if method == "manual-fine" else sys.executable
                        row = trial(python, case, method, seed, args.device, clock, env)
                        emit({"kind": "result", "case": case, "seed": seed, "method": method, "clock": clock, **row})
                        count += 1
                        errors += int(row["status"] != "ok")
        if any(Path(cache_dir).iterdir()):
            raise RuntimeError("timing subprocess wrote Python bytecode")
    emit({"kind": "complete", "trials": count, "errors": errors})
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cpu-xla", "metal", "cuda-mlx", "cuda-xla"))
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--baseline-python")
    parser.add_argument("--baseline-wheel", type=Path)
    parser.add_argument("--verify-wheel", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--clock", choices=CLOCKS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify_wheel is not None:
        emit(install_record(args.verify_wheel))
        return 0
    if args.worker:
        worker(args)
        return 0
    if not all((args.device, args.wheel, args.baseline_python, args.baseline_wheel)):
        parser.error("supply a device and both installed wheels")
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("select one physical CUDA GPU")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
