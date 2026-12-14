"""Fresh-process L-BFGS benchmark on the frozen NeXDE CPU PDE fixtures."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from typing import NamedTuple


HERE = Path(__file__).resolve().parent
PLAN = HERE / "data/cpu-lbfgs-workshop/plan.json"
ENVIRONMENTS = {
    "pina": "pina-env", "torchphysics": "torchphysics-env", "physicsnemo": "physicsnemo-env"
}
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class Engine(NamedTuple):
    load: object
    objective: object
    predict: object
    owner: object


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def engine_for(method, case, plan):
    import numpy as np

    from matched_adapters import ArrayAD, PublishedFit
    from nexde import MLP, Trainer

    if method.startswith("nexde"):
        device = "cpu-xla" if method.startswith("nexde-xla") else "cpu"
        model = MLP(case.widths, device=device, dtype="float64", parameters=case.weights,
                    hard_constraints=case.hard_constraints)
        trainer = Trainer(model, case.terms, optimizer="lbfgs", lr=plan["nexde_initial_step"],
                          history_size=plan["history_size"])

        def load(values):
            model._set_state(tuple(model.backend.array(value) for value in values))

        return Engine(load, trainer.loss_and_gradient, model.predict, trainer)

    if method.startswith("jax-"):
        arm = ArrayAD(case, "cpu", method, "float64")

        def load(values):
            arm.params = tuple(arm.backend.array(value) for value in values)

        return Engine(load, arm.initial, lambda points: arm.prediction(points)[0], arm)

    if method == "pinnx":
        from compare_nexde import FROZEN
        from pinnx_control import PINNxFit

        rates = json.loads(FROZEN.read_text())["learning_rates"]
        arm = PINNxFit(case, "cpu", "float64", rates)

        def load(values):
            for index, arrays in _by_key(arm.parameter_order, values).items():
                state = arm.trainer.params[index]
                state.value = {**state.value, **{name: arm.jnp.asarray(value) for name, value in arrays.items()}}

        return Engine(load, arm.initial, lambda points: arm.prediction(points)[0], arm)

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    solver = PublishedFit(case, "cpu", method.removesuffix("-native")).solver
    if any(value.device.type != "cpu" or value.dtype != torch.float64 for value in solver.parameters):
        raise RuntimeError(f"{method} did not use CPU float64 parameters")

    def load(values):
        with torch.no_grad():
            for i, layer in enumerate(solver.layers):
                layer.weight.copy_(torch.from_numpy(np.asarray(values[2*i]).T.copy()))
                layer.bias.copy_(torch.from_numpy(np.asarray(values[2*i+1]).copy()))

    return Engine(load, solver.initial, solver.predict, solver)


def _by_key(order, values):
    blocks = defaultdict(dict)
    for (index, name), value in zip(order, values, strict=True):
        blocks[index][name] = value
    return blocks


def optimize_scipy(engine, initial, unpack, record, plan, cap):
    import numpy as np
    from scipy.optimize import minimize

    evaluations = accepted = 0

    def objective(vector):
        nonlocal evaluations
        evaluations += 1
        engine.load(unpack(vector))
        loss, direction = engine.objective()
        return loss, np.concatenate([np.ravel(value) for value in direction])

    def callback(intermediate_result):
        nonlocal accepted
        accepted += 1
        if accepted % plan["validation_every"] == 0:
            record(accepted, accepted, evaluations, load=partial(engine.load, unpack(intermediate_result.x)))

    answer = minimize(objective, initial, jac=True, method="L-BFGS-B", callback=callback,
                      options={**plan["scipy"], "maxiter": cap, "maxcor": plan["history_size"]})
    if (answer.nit, answer.nfev, answer.njev) != (accepted, evaluations, evaluations):
        raise RuntimeError("SciPy counters disagree with the observed callbacks")
    engine.load(unpack(answer.x))
    return accepted, accepted, evaluations, str(answer.message), "scipy-lbfgs-b-unbounded"


def optimize_nexde(engine, record, plan, cap):
    trainer = engine.owner
    optimizer = trainer._lbfgs
    evaluate, advance = optimizer.evaluate, optimizer.advance
    evaluations = accepted = 0

    def counted_evaluate(state):
        nonlocal evaluations
        evaluations += 1
        return evaluate(state)

    def counted_advance(state, rate, previous):
        nonlocal accepted
        new_state, loss, next_evaluation = advance(state, rate, previous)
        accepted += new_state is not state
        return new_state, loss, next_evaluation

    optimizer.evaluate, optimizer.advance = counted_evaluate, counted_advance

    def checkpoint(iteration, _loss):
        record(iteration, accepted, evaluations)

    trainer.fit(cap, record_every=plan["validation_every"], callback=checkpoint)
    return trainer.iteration, accepted, evaluations, "iteration limit", "nexde-armijo-lbfgs"


def optimize_torch(engine, record, plan, cap):
    solver = engine.owner
    torch = solver.torch
    evaluations = 0

    class CountedLBFGS(torch.optim.LBFGS):
        searching = False
        accepted = 0

        def _directional_evaluate(self, *args):
            self.searching = True
            try:
                return super()._directional_evaluate(*args)
            finally:
                self.searching = False

        def _add_grad(self, step_size, update):
            super()._add_grad(step_size, update)
            if not self.searching and float(step_size) != 0:
                self.accepted += 1

    stride = plan["validation_every"]
    config = dict(plan["pytorch"])
    solver.optim = optimizer = CountedLBFGS(solver.parameters, lr=1, history_size=plan["history_size"],
                                            max_iter=stride, max_eval=config.pop("max_eval_per_block"), **config)
    state = optimizer.state[solver.parameters[0]]
    iterations = 0
    reason = "iteration limit"

    def closure():
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad(set_to_none=True)
        loss = solver._loss()
        loss.backward(inputs=solver.parameters)
        solver._clear()
        return loss

    while iterations < cap:
        previous = optimizer.accepted
        optimizer.param_groups[0]["max_iter"] = min(stride, cap - iterations)
        optimizer.step(closure)
        iterations = state["n_iter"]
        record(iterations, optimizer.accepted, evaluations)
        if optimizer.accepted == previous:
            reason = "no additional accepted update"
            break
    if state["func_evals"] != evaluations:
        raise RuntimeError("PyTorch counters disagree with the observed closures")
    return iterations, optimizer.accepted, evaluations, reason, "pytorch-strong-wolfe-lbfgs"


def worker(args, plan):
    import numpy as np

    from matched_targets import host_peak
    from target_cases import target_case

    catalog = json.loads((HERE / "matched_suite.json").read_text())["cases"]
    spec = next(case for case in catalog if case["name"] == args.case)
    case = target_case(spec, args.seed, "cpu")
    engine = engine_for(args.method, case, plan)
    shapes = [value.shape for value in case.weights]
    offsets = (0, *np.cumsum([math.prod(shape) for shape in shapes]))
    initial = np.concatenate([np.ravel(value) for value in case.weights])
    initial_loss, gradient = engine.objective()
    direction = np.concatenate([np.ravel(value) for value in gradient])
    if not math.isfinite(initial_loss) or not np.isfinite(direction).all():
        raise FloatingPointError("nonfinite initial value or gradient")

    def unpack(vector):
        return tuple(vector[lo:hi].reshape(shape) for lo, hi, shape in zip(offsets, offsets[1:], shapes))

    norm = np.linalg.norm(case.reference)
    checks, blocks = [], []
    started_block = None
    target = plan["cases"][args.case]

    def record(iterations, accepted, evaluations, *, load=None):
        nonlocal started_block
        if checks and (iterations, evaluations) == (checks[-1]["iterations"], checks[-1]["optimizer_value_gradient_calls"]):
            return
        if started_block is not None:
            blocks.append(perf_counter() - started_block)
        if load is not None:
            load()
        prediction = np.asarray(engine.predict(case.validation), dtype=np.float64)
        if prediction.shape != case.reference.shape:
            raise RuntimeError("prediction shape differs from the frozen reference")
        relative_l2 = float(np.linalg.norm(prediction - case.reference) / norm)
        loss, _ = engine.objective()
        if not (math.isfinite(relative_l2) and math.isfinite(loss)):
            raise FloatingPointError("nonfinite independent validation")
        checks.append({"iterations": iterations, "accepted_iterations": accepted,
                       "optimizer_value_gradient_calls": evaluations, "field_relative_l2": relative_l2,
                       "common_loss": float(loss), "target_met": relative_l2 <= target["field_l2"] and loss <= target["loss"],
                       "elapsed_s": perf_counter() - args.started})
        started_block = perf_counter()

    record(0, 0, 0)
    setup = started_block - args.started
    cap = 10 if args.smoke else plan["iteration_cap"]
    if args.method.startswith("nexde") and args.method.endswith("-native"):
        iterations, accepted, evaluations, reason, method = optimize_nexde(engine, record, plan, cap)
    elif args.method == "deepxde-native":
        iterations, accepted, evaluations, reason, method = optimize_torch(engine, record, plan, cap)
    else:
        iterations, accepted, evaluations, reason, method = optimize_scipy(engine, initial, unpack, record, plan, cap)
    record(iterations, accepted, evaluations)
    total = perf_counter() - args.started
    hit = next((row for row in checks if row["target_met"]), None)
    np.save(args.gradient, direction, allow_pickle=False)
    return {"status": "ok", "optimizer": method, "initial_loss": initial_loss,
            "final_loss": checks[-1]["common_loss"], "final_l2": checks[-1]["field_relative_l2"],
            "attempted_iterations": iterations, "accepted_iterations": accepted,
            "optimizer_value_gradient_calls": evaluations, "audit_value_gradient_calls": 1 + len(checks),
            "elapsed_to_final_s": total, "setup_s": setup, "first_block_s": blocks[0] if blocks else None,
            "warm_s": sum(blocks[1:]) if len(blocks) > 1 else None, "worker_cpu_s": process_time(),
            "training_blocks_s": blocks, "validation": checks, "time_to_target": hit,
            "stop_reason": reason, "host_peak_rss_bytes": host_peak()}


def emit(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def inspect(wheel):
    from compare_nexde import _versions, verify_wheel

    libraries = ("nexde", "numpy", "scipy", "torch", "jax", "jaxlib", "deepxde", "neurodiffeq", "pinnx",
                 "braintools", "brainstate", "brainunit", "optax", "pina-mathlab", "torchphysics", "nvidia-physicsnemo")
    return {"wheel": wheel.name, "sha256": verify_wheel(wheel), "python": platform.python_version(),
            "versions": _versions(libraries)}


def process(python, environment, arguments, timeout):
    return subprocess.run([str(python), "-B", str(Path(__file__).resolve()), *arguments],
                          env=environment, text=True, capture_output=True, timeout=timeout)


def run(args, plan):
    import numpy as np

    active = [args.method] if args.method else plan["methods"]
    seeds = [args.seed] if args.seed is not None else plan["seeds"]
    cases = [args.case] if args.case else list(plan["cases"])
    release_controls = json.loads((HERE / "nexde_compare.json").read_text())["published_controls"]
    environments = {}
    env = {**os.environ, **dict.fromkeys(THREADS, "1"), "JAX_ENABLE_COMPILATION_CACHE": "false",
           "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0"}
    scoped = args.case is not None or args.seed is not None or args.method is not None or args.smoke
    for method in active:
        label = ENVIRONMENTS.get(method, "main-env")
        if label not in environments:
            python = args.env_root / label / "bin/python"
            wheel = args.wheel313 if label == "main-env" else args.wheel311
            result = process(python, env, ["--inspect", str(wheel)], args.timeout)
            result.check_returncode()
            environments[label] = python, json.loads(result.stdout)
            details = environments[label][1]
            abi = "cp313" if label == "main-env" else "cp311"
            if details["sha256"] != plan["wheel_sha256"][abi] or details["versions"]["nexde"] != plan["candidate_version"]:
                raise RuntimeError(f"{label} must install the frozen nexde {plan['candidate_version']} wheel")
            if details["versions"]["scipy"] != plan["scipy_version"]:
                raise RuntimeError(f"{label} must install SciPy {plan['scipy_version']}")
        control = method.removesuffix("-native")
        if control in release_controls:
            package, version = release_controls[control]
            if environments[label][1]["versions"][package] != version:
                raise RuntimeError(f"{label} must install {package} {version}")

    files = (PLAN, Path(__file__), *(HERE / filename for filename in (
        "adapters.py", "cases.py", "compare_nexde.py", "matched.py", "matched_adapters.py", "matched_cases.py",
        "matched_suite.json", "matched_targets.py", "nexde_compare.json", "pinnx_control.py", "target_cases.py")))
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() if sys.platform == "darwin" else platform.processor()
    emit({"kind": "metadata", "frozen_run": not scoped, "cpu": cpu, "platform": platform.platform(),
          "load_average_at_start": os.getloadavg(), "methods": active, "cases": cases, "seeds": seeds,
          "input_sha256": {path.name: digest(path) for path in files},
          "environments": {key: data for key, (_, data) in environments.items()}})

    total = errors = 0
    with TemporaryDirectory(prefix="nexde-cpu-lbfgs-") as directory:
        for case_index, case in enumerate(cases):
            for seed_index, seed in enumerate(seeds):
                shift = (case_index + seed_index) % len(active)
                roster = active[shift:] + active[:shift]
                if (case_index + seed_index) % 2:
                    roster.reverse()
                stats, gradients = {}, {}
                for method in roster:
                    print(f"{case} / {seed} / {method}", file=sys.stderr, flush=True)
                    python = environments[ENVIRONMENTS.get(method, "main-env")][0]
                    gradient = Path(directory) / (method + ".npy")
                    command = ["--worker", "--method", method, "--case", case, "--seed", str(seed),
                               "--gradient", str(gradient)]
                    if args.smoke:
                        command.append("--smoke")
                    began = perf_counter()
                    try:
                        result = process(python, env, [*command, "--started", repr(began)], args.timeout)
                        if result.returncode:
                            raise RuntimeError(result.stderr.strip().splitlines()[-1] if result.stderr.strip() else
                                               f"worker exited with status {result.returncode}")
                        row = json.loads(result.stdout)
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                        row = {"status": "error", "reason": str(exc).replace(directory, "<trial>")}
                    total += 1
                    errors += row["status"] != "ok"
                    stats[method] = row
                    emit({"kind": "result", "case": case, "seed": seed, "method": method,
                          "process_wall_s": perf_counter() - began, **row})
                if "nexde" in gradients:
                    a = gradients["nexde"]
                    for method in active:
                        if method != "nexde" and method in gradients:
                            b = gradients[method]
                            emit({"kind": "initial_check", "case": case, "seed": seed, "method": method,
                                  "loss_relative_difference": abs(stats["nexde"]["initial_loss"] / stats[method]["initial_loss"] - 1),
                                  "gradient_relative_l2": float(np.linalg.norm(a-b) / np.linalg.norm(b))})
    emit({"kind": "complete", "trials": total, "errors": errors})
    return int(errors != 0)


def main():
    plan = json.loads(PLAN.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-root", type=Path)
    parser.add_argument("--wheel311", type=Path)
    parser.add_argument("--wheel313", type=Path)
    parser.add_argument("--case", choices=plan["cases"])
    parser.add_argument("--seed", type=int, choices=plan["seeds"])
    parser.add_argument("--method", choices=plan["methods"])
    parser.add_argument("--timeout", type=float, default=240.)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--inspect", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inspect:
        with redirect_stdout(sys.stderr):
            row = inspect(args.inspect)
        emit(row)
        return 0
    if args.worker:
        with redirect_stdout(sys.stderr):
            row = worker(args, plan)
        emit(row)
        return 0
    if not all((args.env_root, args.wheel311, args.wheel313)):
        parser.error("provide the benchmark environment directory and both compatible published wheels")
    return run(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
