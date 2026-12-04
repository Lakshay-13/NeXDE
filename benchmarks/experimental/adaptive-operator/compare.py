"""Replay the frozen adaptive DeepONet comparison with an installed nexde wheel."""

from argparse import ArgumentParser, SUPPRESS
from contextlib import redirect_stdout
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import os
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
sys.path.insert(0, str(BENCHMARKS))
from compare_nexde import _pair, _versions, verify_wheel
from matched import emit
from matched_targets import host_peak, within_target


PLAN = HERE / "plan.json"
INPUTS = (PLAN, HERE / "PLAN.md", Path(__file__), *(BENCHMARKS / name for name in (
    "compare_nexde.py", "matched.py", "matched_adapters.py", "matched_targets.py", "summarize_matched.py",
    "adapters.py", "cases.py")))


@dataclass(frozen=True)
class Case:
    coordinates: object
    sensors: object
    forcing: object
    validation: tuple
    reference: object
    weights: tuple
    layers: tuple
    rank: int


def make_case(plan, spec, seed, dtype):
    import numpy as np

    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(.01, .99, size=spec["coordinates"])).astype(dtype)[:, None]
    bounds = [[.35, -1.2], [1.5, 1.2]]
    sensors = rng.uniform(*bounds, (spec["profiles"], 2)).astype(dtype)
    sensors = sensors[np.lexsort(sensors.T[::-1])]
    test_x = np.linspace(0, 1, plan["validation_coordinates"], dtype=dtype)[:, None]
    test_sensors = np.random.default_rng(plan["validation_seed"]).uniform(
        *bounds, (plan["validation_profiles"], 2)).astype(dtype)
    truth = np.prod(test_sensors.astype(np.float64), axis=1, keepdims=True)*np.sin(np.pi*test_x.astype(np.float64).T)
    forcing = -np.pi**2*np.prod(sensors, axis=1, keepdims=True)*np.sin(np.pi*x.T)
    rank, trunk, branch = plan["rank"], plan["trunk_hidden"], plan["branch_hidden"]
    layers = ((1, *trunk, rank), (1, *branch, rank), (1, *branch, rank))
    starting = np.random.default_rng(seed)
    weights = []
    for widths in layers:
        for left, right in zip(widths, widths[1:]):
            bound = np.sqrt(6/(left+right))
            weights.extend((starting.uniform(-bound, bound, (left, right)).astype(dtype), np.zeros(right, dtype=dtype)))
    weights.extend((np.ones(len(trunk), dtype=dtype), np.ones(1, dtype=dtype), np.ones(1, dtype=dtype),
                    np.zeros(1, dtype=dtype)))
    return Case(x, sensors, forcing, (test_x, test_sensors), truth, tuple(weights), layers, rank)


class Native:
    def __init__(self, case, route, dtype):
        import numpy as np
        from nexde import DeepONet, HardConstraint, Term, Trainer, coordinate, field, sin

        x, a, b = (coordinate(i) for i in range(3))
        cloud = np.column_stack((np.tile(case.coordinates, (len(case.sensors), 1)),
                                 np.repeat(case.sensors, len(case.coordinates), axis=0)))
        self.model = DeepONet(1, 2, trunk_hidden=case.layers[0][1:-1], branch_hidden=case.layers[1][1:-1],
                              rank=case.rank, branches=((0,), (1,)), branch_activation="expr:z + 0.01*z**3",
                              trunk_adaptive_activation="layerwise", branch_adaptive_activation="shared",
                              hard_constraints=(HardConstraint(0, 0, x*(1-x)),),
                              parameters=case.weights, device=route, dtype=dtype)
        self.backend = self.model.backend
        self.trainer = Trainer(self.model, (Term(cloud, field().d(0, 0) + np.pi**2*a*b*sin(np.pi*x)),))

    def initial(self):
        return self.trainer.loss_and_gradient()

    def fit(self, count, rate):
        self.trainer.lr = rate
        self.trainer.fit(count, record_every=count)

    @property
    def completed_updates(self):
        return self.trainer.iteration

    def predict(self, coordinates, sensors):
        return self.model.predict_grid(coordinates, sensors)[..., 0]

    def synchronize(self):
        self.backend.synchronize()


class DeepXDE:
    def __init__(self, case, device, dtype):
        import torch
        import deepxde as dde

        self.xp = torch
        self.target = torch.device("mps" if device == "metal" else device)
        self.dtype = getattr(torch, dtype)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.set_default_device(self.target)
        dde.config.set_default_float(dtype)
        self.net = dde.nn.MIONetCartesianProd(case.layers[1], case.layers[2], case.layers[0], "tanh",
                                               "Glorot uniform", trunk_last_activation=False, merge_operation="mul")
        self.net.apply_output_transform(lambda inputs, raw: raw * (inputs[2]*(1-inputs[2])).T)
        factors = (self.net.trunk, self.net.branch1, self.net.branch2)
        for i, (factor, values) in enumerate(zip(factors, case.weights[-4:-1], strict=True)):
            factor.scales = torch.nn.Parameter(self.array(values))
            activation = torch.tanh if i == 0 else lambda z: z + .01*z**3
            factor.activation = [
                lambda z, layer=layer, factor=factor, activation=activation: activation(z*factor.scales[layer])
                for layer in range(len(values))
            ]
        self.layers = tuple(layer for factor in factors for layer in factor.linears)
        self.scales = tuple(factor.scales for factor in factors)
        with torch.no_grad():
            for layer, weight, bias in zip(self.layers, case.weights[:-4:2], case.weights[1:-4:2], strict=True):
                layer.weight.copy_(self.array(weight.T))
                layer.bias.copy_(self.array(bias))
            self.net.b.copy_(self.array(case.weights[-1][0]))
        self.x, self.a, self.b, self.forcing = map(self.array, (case.coordinates, case.sensors[:, :1],
                                                               case.sensors[:, 1:], case.forcing))
        self.tangent = torch.ones_like(self.x)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=.006, fused=device == "cuda")
        assert all(p.device.type == self.target.type and p.dtype == self.dtype for p in self.net.parameters())

    def array(self, value):
        return self.xp.as_tensor(value, device=self.target, dtype=self.dtype)

    def loss(self):
        jvp = self.xp.func.jvp

        def physical(x):
            return x*(1-x)*self.net.trunk(x)

        def first(x):
            return jvp(physical, (x,), (self.tangent,))[1]

        second = jvp(first, (self.x,), (self.tangent,))[1]
        branches = self.net.branch1(self.a)*self.net.branch2(self.b)
        residual = branches @ second.T - 2*self.net.b - self.forcing
        return self.xp.mean(residual*residual)

    def initial(self):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss()
        loss.backward()

        def gradient(parameter):
            return parameter.grad.detach().cpu().numpy().copy()

        mats = tuple(part for layer in self.layers for part in (gradient(layer.weight).T, gradient(layer.bias)))
        return float(loss.detach().cpu()), (*mats, *map(gradient, self.scales), gradient(self.net.b).reshape(1))

    def fit(self, count, rate):
        self.optimizer.param_groups[0]["lr"] = rate
        for _ in range(count):
            self.optimizer.zero_grad(set_to_none=True)
            self.loss().backward()
            self.optimizer.step()

    @property
    def completed_updates(self):
        steps = {float(self.optimizer.state[p]["step"].item()) for p in self.net.parameters()}
        count, = steps
        return int(count) if count.is_integer() else None

    def predict(self, coordinates, sensors):
        with self.xp.no_grad():
            return self.net(tuple(map(self.array, (sensors[:, :1], sensors[:, 1:], coordinates)))).cpu().numpy()

    def synchronize(self):
        if self.target.type != "cpu":
            getattr(self.xp, self.target.type).synchronize()


def compiled_control(case, route, dtype):
    from matched_adapters import ArrayAD
    from nexde.backend import Backend

    class JVP(ArrayAD):
        def __init__(self):
            backend = self.backend = Backend(route, dtype)
            xp = backend.xp
            jax = backend.jax if route.endswith("-xla") else None
            self.iteration = 0
            self.spans = []
            start = 0
            for widths in case.layers:
                end = start + 2*(len(widths)-1)
                self.spans.append(slice(start, end))
                start = end
            with backend.scope():
                self.params = tuple(backend.array(value) for value in case.weights)
                self.m = tuple(xp.zeros_like(p) for p in self.params)
                self.v = tuple(xp.zeros_like(p) for p in self.params)
                x, sensors, forcing = map(backend.array, (case.coordinates, case.sensors, case.forcing))
                tangent = xp.ones_like(x)

                def derivative(fn, values):
                    if jax is not None:
                        return jax.jvp(fn, (values,), (tangent,))[1]
                    return xp.jvp(fn, [values], [tangent])[1][0]

                def objective(params):
                    def physical(positions):
                        return positions*(1-positions)*self.factor(positions, params, 0)

                    second = derivative(lambda positions: derivative(physical, positions), x)
                    residual = self.branches(sensors, params) @ second.T - 2*params[-1] - forcing
                    return xp.mean(residual*residual)

                vg = (jax if jax is not None else xp).value_and_grad(objective)
                self._vg = backend.compile(vg, True)

                def step(params, m, v, correction):
                    _, gradient = vg(params)
                    m = tuple(.9*a+(1-.9)*g for a, g in zip(m, gradient))
                    v = tuple(.999*b+(1-.999)*(g*g) for b, g in zip(v, gradient))
                    params = tuple(p-correction[0]*a/(xp.sqrt(b)/correction[1]+1e-8) for p, a, b in zip(params, m, v))
                    return params, m, v

                if jax is None:
                    self._step = backend.compile(step, True)
                    self._repeat = None
                else:
                    def repeat(state, corrections):
                        def advance(carry, correction):
                            state, count = carry
                            return (step(*state, correction), count+1), None

                        return jax.lax.scan(advance, (state, 0), corrections)[0]

                    self._repeat = backend.compile(repeat, True)
                backend.evaluate(self.params, self.m, self.v, x, sensors, forcing)

        def factor(self, x, params, index):
            weights = params[self.spans[index]]
            scales = params[index-4]
            for layer, (weight, bias) in enumerate(zip(weights[:-2:2], weights[1:-2:2])):
                z = (x @ weight + bias)*scales[layer]
                x = self.backend.xp.tanh(z) if index == 0 else z+.01*z**3
            return x @ weights[-2] + weights[-1]

        def branches(self, sensors, params):
            return self.factor(sensors[:, :1], params, 1)*self.factor(sensors[:, 1:], params, 2)

        def predict(self, coordinates, sensors):
            with self.backend.scope():
                x, sensors = map(self.backend.array, (coordinates, sensors))
                trunk = self.factor(x, self.params, 0)
                return self.backend.host((self.branches(sensors, self.params) @ trunk.T+self.params[-1])*(x*(1-x)).T)

    return JVP()


def arm_and_memory(case, device, method, dtype):
    peak = lambda: None
    driver_memory = lambda: None
    if method == "deepxde":
        arm = DeepXDE(case, device, dtype)
        if device == "cuda":
            peak = arm.xp.cuda.max_memory_allocated
        elif device == "metal":
            driver_memory = arm.xp.mps.driver_allocated_memory
        return arm, peak, driver_memory
    xla = method in ("nexde-xla", "jax-jvp")
    route = device+"-xla" if xla else ("cuda-mlx" if device == "cuda" else device)
    if route in ("metal", "cuda-mlx"):
        import mlx.core as mx

        mx.reset_peak_memory()
        peak = mx.get_peak_memory
    arm = Native(case, route, dtype) if method.startswith("nexde") else compiled_control(case, route, dtype)
    assert arm.backend.device == route and arm.backend.dtype_name == dtype
    if device == "cuda" and xla:
        peak = lambda: arm.backend.jax_device.memory_stats().get("peak_bytes_in_use")
    return arm, peak, driver_memory


def worker(args, plan, spec):
    with redirect_stdout(sys.stderr):
        import numpy as np

        dtype = plan["platforms"][args.device]["dtype"]
        case = make_case(plan, spec, args.seed, dtype)
        arm, peak, driver_memory = arm_and_memory(case, args.device, args.method, dtype)
        initial_loss, gradients = arm.initial()
        arm.synchronize()
        direction = np.concatenate([item.ravel() for item in gradients]).astype(np.float64)
        if not np.isfinite(initial_loss) or not np.isfinite(direction).all():
            raise FloatingPointError("initial objective and gradient must be finite")
        setup = perf_counter()-args.started

        norms = np.linalg.norm(case.reference, axis=1)
        rates = dict(plan["learning_rates"])
        batches, validations = [], []
        steps = plan["batch_updates"] if args.smoke else plan["steps"]
        target, rate, completed = None, None, 0
        while completed < steps:
            rate = rates.get(completed, rate)
            block = min(plan["batch_updates"], steps-completed)
            begin = perf_counter()
            arm.fit(block, rate)
            arm.synchronize()
            batches.append(perf_counter()-begin)
            completed += block
            if completed != steps and completed % plan["validation_every"]:
                continue
            begin = perf_counter()
            predicted = arm.predict(*case.validation)
            arm.synchronize()
            if not np.isfinite(predicted).all() or np.any(predicted[:, [0, -1]] != 0):
                raise FloatingPointError("validation requires finite predictions with exact zero endpoints")
            differences = np.linalg.norm(predicted.astype(np.float64)-case.reference, axis=1)
            summary = {"updates": completed, "field_relative_l2": float(np.linalg.norm(differences)/np.linalg.norm(norms)),
                       "field_relative_by_component": (differences/norms).tolist(), "coefficient_relative_error": {},
                       "validation_s": perf_counter()-begin}
            validations.append(summary)
            if target is None and within_target(summary, spec):
                target = {**summary, "elapsed_s": perf_counter()-args.started}
        loss, _ = arm.initial()
        arm.synchronize()
        total = perf_counter()-args.started
        observed = arm.completed_updates
        if not np.isfinite(loss) or type(observed) is not int or observed != steps:
            raise RuntimeError(f"expected {steps} updates with finite loss, observed {observed} with loss {loss}")
        np.save(args.gradient, direction, allow_pickle=False)
    emit({"status": "ok", "dtype": dtype, "steps": steps, "observed_updates": observed,
          "initial_loss": initial_loss, "final_loss": loss, "total_s": total, "first_block_s": batches[0],
          "warm_s": sum(batches[1:]), "setup_s": setup, "block_times_s": batches, "validation": validations,
          "time_to_target": target, "host_peak_rss_bytes": host_peak(), "device_peak_allocated_bytes": peak(),
          "mps_driver_allocated_bytes_at_end": driver_memory()})


def trial(args, spec, seed, method, gradient):
    command = [sys.executable, str(Path(__file__)), "--worker", "--device", args.device, "--case", spec["name"],
               "--seed", str(seed), "--method", method, "--gradient", str(gradient)]
    start = perf_counter()
    env = dict(os.environ)
    if args.device == "cuda":
        cache = gradient.with_suffix("")
        cache = cache.with_name(f"{spec['name']}-{seed}-{cache.name}-ptx")
        cache.mkdir()
        env["MLX_PTX_CACHE_DIR"] = str(cache)
        env["CUDA_CACHE_DISABLE"] = "1"
    try:
        run = subprocess.run([*command, "--started", repr(start), *(["--smoke"] if args.smoke else [])],
                             capture_output=True, text=True, timeout=300, check=False, env=env)
        if run.returncode:
            raise RuntimeError(f"exit code {run.returncode}\n{run.stderr[-6000:]}")
        result = json.loads(run.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        result = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": spec["name"], "seed": seed, "method": method,
            "process_wall_s": perf_counter()-start, **result}


def suite(args, plan):
    import numpy as np

    gpu = None
    if args.device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if not visible or "," in visible:
            raise ValueError("select one CUDA device in CUDA_VISIBLE_DEVICES")
        gpu = subprocess.check_output(["nvidia-smi", "-i", visible,
                                       "--query-gpu=name,driver_version,memory.total,compute_cap,memory.used,utilization.gpu",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
    settings = plan["platforms"][args.device]
    cases = plan["cases"][:1] if args.smoke else plan["cases"]
    seeds = plan["seeds"][:1] if args.smoke else plan["seeds"]
    methods = settings["candidates"]+settings["comparators"]
    versions = _versions(("nexde", "numpy", "deepxde", "torch", "jax", "jaxlib", "mlx"))
    if versions["deepxde"] != plan["deepxde_version"]:
        raise RuntimeError(f"install DeepXDE {plan['deepxde_version']}")
    emit({"kind": "metadata", "device": args.device, "system": platform.platform(), "python": platform.python_version(),
          "gpu": gpu, "load_average": os.getloadavg(), "versions": versions, "cases": cases, "seeds": seeds,
          "methods": methods, "wheel": args.wheel.name, "wheel_sha256": verify_wheel(args.wheel),
          "frozen_run": not args.smoke, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
          "compiler_caches": {"jax_persistent": False, "cuda_driver": False if gpu else None,
                              "mlx_cuda_ptx": "empty per process" if gpu else None},
          "inputs_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in INPUTS}})
    count, errors = 0, 0
    with TemporaryDirectory(prefix="nexde-adaptive-operator-") as directory:
        for case_index, spec in enumerate(cases):
            for seed_index, seed in enumerate(seeds):
                offset = (case_index+seed_index) % len(methods)
                order = methods[offset:]+methods[:offset]
                if seed_index % 2:
                    order.reverse()
                results, directions = {}, {}
                for method in order:
                    gradient = Path(directory) / (method+".npy")
                    row = results[method] = trial(args, spec, seed, method, gradient)
                    emit(row)
                    count += 1
                    if row["status"] == "ok":
                        directions[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                for a in settings["candidates"]:
                    for b in settings["comparators"]:
                        emit(_pair(results[a], results[b], directions, spec, plan, require_observed=True))
    emit({"kind": "complete", "trials": count, "errors": errors})
    return int(bool(errors))


def main():
    os.environ.update(DDE_BACKEND="pytorch", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1", PYTORCH_ENABLE_MPS_FALLBACK="0",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_DEFAULT_MATMUL_PRECISION="highest",
                      JAX_ENABLE_COMPILATION_CACHE="false")
    plan = json.loads(PLAN.read_text())
    specs = {case["name"]: case for case in plan["cases"]}
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--device", required=True, choices=plan["platforms"])
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--worker", action="store_true", help=SUPPRESS)
    cli.add_argument("--case", choices=specs, help=SUPPRESS)
    cli.add_argument("--method", help=SUPPRESS)
    cli.add_argument("--seed", type=int, help=SUPPRESS)
    cli.add_argument("--gradient", type=Path, help=SUPPRESS)
    cli.add_argument("--started", type=float, help=SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        worker(args, plan, specs[args.case])
        return 0
    if args.wheel is None:
        cli.error("supply the installed nexde wheel")
    return suite(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
