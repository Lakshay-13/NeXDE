"""Compare installed solvers on a periodic mixed-activation PDE system."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


PROTOCOL = Path(__file__).with_name("protocol.json")
BENCHMARKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCHMARKS))
from compare_nexde import FROZEN, _pair, verify_wheel  # noqa: E402
from matched_targets import host_peak, within_target  # noqa: E402


CONFIG = json.loads(PROTOCOL.read_text())
os.environ.update(PYTORCH_ENABLE_MPS_FALLBACK="0", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                  JAX_ENABLE_COMPILATION_CACHE="false", MLX_ENABLE_TF32="0",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1")


def feature_columns(x, xp):
    a, b = x[..., 0], x[..., 1]
    return xp.stack((xp.sin(a), xp.cos(a), xp.sin(b), xp.cos(b)), axis=-1)


def physical_terms(x, xp, u, v, uxx, uxy, uyy, vxx, vxy, vyy):
    a, b = x[..., 0], x[..., 1]
    s, c = xp.sin(a+b), xp.cos(a-b)
    return -uxx-uyy+.5*uxy+.25*v-1.5*s-.125*c, -vxx-vyy-.5*vxy+.25*u-.75*c-.25*s


def sine_layer(value, xp):
    wave = xp.sin(value)
    if "expression_activation" in CONFIG:
        wave = wave + .05 * value**3
    return wave


def data(seed, dtype, adaptive_activation=None):
    import numpy as np

    train, holdout, init = (np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3))
    points = train.uniform(-math.pi, math.pi, (CONFIG["case"]["points"], 2)).astype(dtype)
    validation = holdout.uniform(-math.pi, math.pi, (CONFIG["validation_points"], 2)).astype(dtype)
    x, y = validation.astype("float64").T
    reference = np.column_stack((np.sin(x+y), .5*np.cos(x-y)))
    widths = CONFIG["widths"]
    weights = []
    for n, m in zip(widths, widths[1:]):
        limit = math.sqrt(6/(n+m))
        weights.extend((init.uniform(-limit, limit, (n, m)).astype(dtype), np.zeros(m, dtype=dtype)))
    if adaptive_activation is not None:
        count = 1 if adaptive_activation == "shared" else len(widths) - 2
        weights.append(np.ones(count, dtype=dtype))
    return points, tuple(weights), validation, reference


class NativeFit:
    def __init__(self, method, dtype, points, weights, adaptive_activation=None):
        from nexde import FeatureMap, MLP, Term, Trainer, coordinate, cos, field, sin

        x, y = coordinate(0), coordinate(1)
        u, v = field(), field(1)
        scaling = {} if adaptive_activation is None else {"adaptive_activation": adaptive_activation}
        model = MLP(CONFIG["widths"], activation=(CONFIG.get("expression_activation", "sin"), "gelu"),
                    parameters=weights, device=method, dtype=dtype,
                    feature_map=FeatureMap(2, (sin(x), cos(x), sin(y), cos(y))), **scaling)
        residual = (-u.d(0, 0)-u.d(1, 1)+.5*u.d(0, 1)+.25*v-1.5*sin(x+y)-.125*cos(x-y),
                    -v.d(0, 0)-v.d(1, 1)-.5*v.d(0, 1)+.25*u-.75*cos(x-y)-.25*sin(x+y))
        self.trainer = Trainer(model, [Term(points, residual)])
        self.model, self.backend = model, model.backend
        self.synchronize = self.backend.synchronize
        self.prediction = self.model.predict
        self.initial = self.trainer.loss_and_gradient
        self.peak = memory(self.backend)

    def fit(self, steps, rate):
        self.trainer.lr = rate
        self.trainer.fit(steps, record_every=steps)

    @property
    def completed_updates(self):
        return self.trainer.iteration


def memory(backend):
    if backend.kind == "mlx":
        with backend.scope():
            backend.xp.reset_peak_memory()
        return lambda: backend.xp.get_peak_memory()
    if backend.kind == "jax" and backend.jax_device.platform == "gpu":
        return lambda: backend.jax_device.memory_stats().get("peak_bytes_in_use")
    return lambda: None


class CompiledHessianFit:
    def __init__(self, route, dtype, points, weights, adaptive_activation=None):
        from nexde.backend import Backend

        backend = self.backend = Backend(route, dtype)
        self.synchronize = backend.synchronize
        self.peak = memory(backend)
        xp = backend.xp
        jax = backend.jax if backend.kind == "jax" else None
        if jax is None:
            erf = xp.erf
        else:
            erf = jax.lax.erf
        with backend.scope():
            self.points = backend.array(points)
            parameters = tuple(backend.array(value) for value in weights)
            self.state = (parameters, tuple(map(xp.zeros_like, parameters)), tuple(map(xp.zeros_like, parameters)))

            def network(p, x):
                w0, b0, w1, b1, w2, b2 = p[:6]
                z = feature_columns(x, xp) @ w0 + b0
                if adaptive_activation is not None:
                    z = p[-1][0] * z
                z = sine_layer(z, xp) @ w1 + b1
                if adaptive_activation is not None:
                    z = p[-1][-1] * z
                z = z * ((1 + erf(z / math.sqrt(2))) / 2)
                return z @ w2 + b2

            if jax is not None:
                second = jax.vmap(jax.jacfwd(jax.jacfwd(network, argnums=1), argnums=1), in_axes=(None, 0))

                def curvature(p, x):
                    hessian = second(p, x)
                    return hessian[..., 0, 0], hessian[..., 0, 1], hessian[..., 1, 1]
            else:
                tangents = tuple(xp.broadcast_to(row, self.points.shape) for row in backend.array([[1, 0], [0, 1]]))

                def curvature(p, x):
                    def directional(z, tangent):
                        return xp.jvp(lambda y: network(p, y), [z], [tangent])[1][0]

                    def twice(first, second):
                        return xp.jvp(lambda y: directional(y, first), [x], [second])[1][0]

                    dx, dy = tangents
                    return twice(dx, dx), twice(dx, dy), twice(dy, dy)

            def objective(p, x):
                fields = network(p, x)
                xx, xy, yy = curvature(p, x)
                a, b = physical_terms(x, xp, fields[:, 0], fields[:, 1], xx[:, 0], xy[:, 0], yy[:, 0],
                                      xx[:, 1], xy[:, 1], yy[:, 1])
                return xp.mean(a*a) + xp.mean(b*b)

            vg = (jax.value_and_grad if jax is not None else xp.value_and_grad)(objective)
            self.evaluate = backend.compile(vg, True)
            self.predict = backend.compile(network, True)

            def update(state, rate, points):
                params, old_m, old_v = state
                _, grad = vg(params, points)
                m = tuple(.9 * a + (1-.9) * g for a, g in zip(old_m, grad))
                v = tuple(.999 * b + (1-.999) * (g*g) for b, g in zip(old_v, grad))
                params = tuple(p-rate[0]*a/(xp.sqrt(b)/rate[1]+1e-8) for p, a, b in zip(params, m, v))
                return params, m, v

            self.update = backend.compile(update, True)
            self.scan = None
            if jax is not None:
                def fit_block(state, rates, points):
                    return jax.lax.scan(lambda state, rate: (update(state, rate, points), None), state, rates)[0]

                self.scan = backend.compile(fit_block, True)
            backend.evaluate(self.state, self.points)
        self.iteration = 0

    def initial(self):
        with self.backend.scope():
            loss, gradient = self.evaluate(self.state[0], self.points)
            self.backend.evaluate(loss, gradient)
            return float(self.backend.host(loss)), tuple(self.backend.host(part) for part in gradient)

    def fit(self, steps, rate):
        corrections = [(rate/(1-.9**i), math.sqrt(1-.999**i))
                       for i in range(self.iteration+1, self.iteration+steps+1)]
        with self.backend.scope():
            if self.scan is not None:
                self.state = self.scan(self.state, self.backend.array(corrections), self.points)
            else:
                for i, row in enumerate(corrections, 1):
                    self.state = self.update(self.state, self.backend.array(row), self.points)
                    if i % 8 == 0:
                        self.backend.evaluate(self.state)
            self.backend.evaluate(self.state)
        self.iteration += steps

    @property
    def completed_updates(self):
        return self.iteration

    def prediction(self, points):
        with self.backend.scope():
            return self.backend.host(self.predict(self.state[0], self.backend.array(points)))


class DeepXDEFit:
    def __init__(self, device, dtype, points, weights, adaptive_activation=None):
        os.environ["DDE_BACKEND"] = "pytorch"
        import deepxde as dde
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        if dde.backend.backend_name != "pytorch":
            raise RuntimeError("expected DeepXDE's PyTorch backend")
        self.torch, self.dde = torch, dde
        self.device = "mps" if device == "metal" else device
        self.dtype = getattr(torch, dtype)
        torch.set_default_device(None)
        dde.config.set_default_float(dtype)
        activations = [lambda value: sine_layer(value, torch), torch.nn.functional.gelu, None]
        self.model = dde.nn.FNN(CONFIG["widths"], activations, "Glorot uniform")
        self.model = self.model.to(device=self.device, dtype=self.dtype)
        self.model.apply_feature_transform(lambda x: feature_columns(x, torch))
        with torch.no_grad():
            for i, layer in enumerate(self.model.linears):
                layer.weight.copy_(self.array(weights[2*i]).T)
                layer.bias.copy_(self.array(weights[2*i+1]))
        self.points = self.array(points).requires_grad_()
        self.parameters = tuple(self.model.parameters())
        if adaptive_activation is not None:
            scales = torch.nn.Parameter(self.array(weights[-1]).clone())
            self.model.register_parameter("adaptive_scales", scales)
            self.model.activation = [lambda value: sine_layer(scales[0] * value, torch),
                                     lambda value: torch.nn.functional.gelu(scales[-1] * value), None]
            self.parameters += (scales,)
        self.optimizer = torch.optim.Adam(self.parameters, foreach=False, fused=False)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if self.device == "mps":
            self.mps_peak = 0

    def array(self, values):
        return self.torch.as_tensor(values, device=self.device, dtype=self.dtype)

    def objective(self):
        x, grad = self.points, self.dde.grad
        value = self.model(x)
        u, v = value.unbind(dim=1)
        partials = [grad.hessian(value, x, component=i, i=a, j=b)[:, 0] for i in range(2)
                    for a, b in ((0, 0), (0, 1), (1, 1))]
        a, b = physical_terms(x, self.torch, u, v, *partials)
        return a.square().mean() + b.square().mean()

    def initial(self):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.objective()
        grads = self.torch.autograd.grad(loss, self.parameters)
        self.dde.grad.clear()
        ordered = tuple((grad.T if grad.ndim == 2 else grad).detach().cpu().numpy() for grad in grads)
        return loss.detach().item(), ordered

    def fit(self, steps, rate):
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        for _ in range(steps):
            self.optimizer.zero_grad(set_to_none=True)
            self.objective().backward(inputs=self.parameters)
            self.optimizer.step()
            self.dde.grad.clear()

    @property
    def completed_updates(self):
        steps = {int(self.optimizer.state[param]["step"].item()) for param in self.parameters}
        if len(steps) != 1:
            raise RuntimeError("DeepXDE parameters have different Adam update counts")
        return steps.pop()

    def prediction(self, points):
        with self.torch.no_grad():
            return self.model(self.array(points)).cpu().numpy()

    def synchronize(self):
        if self.device == "mps":
            self.torch.mps.synchronize()
            self.mps_peak = max(self.mps_peak, self.torch.mps.driver_allocated_memory())
        elif self.device == "cuda":
            self.torch.cuda.synchronize()

    def peak(self):
        if self.device == "cuda":
            return self.torch.cuda.max_memory_allocated()
        return None


def measure(args):
    import numpy as np

    device, method = args.device, args.method
    options = CONFIG["devices"][device]
    dtype = options["dtype"]
    adaptive_activation = getattr(args, "adaptive_activation", None)
    points, weights, validation, reference = data(args.seed, dtype, adaptive_activation)
    with redirect_stdout(sys.stderr):
        if method in options["candidates"]:
            arm = NativeFit(method, dtype, points, weights, adaptive_activation)
        elif method == "deepxde":
            arm = DeepXDEFit(device, dtype, points, weights, adaptive_activation)
        else:
            route = {("cpu", "jax-hessian"): "cpu-xla", ("cuda", "jax-hessian"): "cuda-xla",
                     ("metal", "mlx-hessian"): "metal", ("cuda", "mlx-hessian"): "cuda-mlx"}[device, method]
            arm = CompiledHessianFit(route, dtype, points, weights, adaptive_activation)
        loss, gradients = arm.initial()
        arm.synchronize()
        gradient = np.concatenate([g.ravel() for g in gradients])
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise FloatingPointError("invalid initial objective or parameter gradient")
        setup = perf_counter() - args.started
        norms = np.linalg.norm(reference, axis=0)
        measurements, times = [], []
        hit, rate = None, None
        rates = dict(CONFIG["learning_rates"])
        updates = CONFIG["batch_updates"]
        for cursor in range(0, CONFIG["steps"], updates):
            rate = rates.get(cursor, rate)
            start = perf_counter()
            arm.fit(updates, rate)
            arm.synchronize()
            times.append(perf_counter() - start)
            step = cursor + updates
            if step % CONFIG["validation_every"] == 0:
                prediction = arm.prediction(validation)
                arm.synchronize()
                if str(prediction.dtype) != dtype or not np.isfinite(prediction).all():
                    raise FloatingPointError("invalid prediction dtype or values")
                delta = np.linalg.norm(prediction.astype("float64") - reference, axis=0)
                check = {"updates": step, "field_relative_l2": float(np.linalg.norm(delta)/np.linalg.norm(norms)),
                         "field_relative_by_component": (delta/norms).tolist(), "coefficient_relative_error": {},
                         "elapsed_s": perf_counter() - args.started}
                measurements.append(check)
                if hit is None and within_target(check, CONFIG["case"]):
                    hit = check
        final, _ = arm.initial()
        arm.synchronize()
        observed = arm.completed_updates
        if observed != CONFIG["steps"]:
            raise RuntimeError(f"{method} completed {observed} of {CONFIG['steps']} optimizer updates")
        total = perf_counter() - args.started
        np.save(args.gradient, gradient, allow_pickle=False)
        peak = arm.peak()
    return {"status": "ok", "dtype": dtype, "setup_s": setup, "total_s": total, "warm_s": sum(times[1:]),
            "steps": CONFIG["steps"], "observed_updates": observed,
            "first_block_s": times[0], "block_times_s": times, "initial_loss": loss, "final_loss": final,
            "validation": measurements, "time_to_target": hit, "host_peak_rss_bytes": host_peak(),
            "device_peak_allocated_bytes": peak,
            "mps_peak_sampled_driver_bytes": getattr(arm, "mps_peak", None)}


def emit(row):
    print(json.dumps(row, allow_nan=False, sort_keys=True), flush=True)


def versions():
    result = {}
    for package in ("nexde", "jax", "jaxlib", "numpy", "mlx", "deepxde", "torch"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def processor():
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=10).strip()
    if sys.platform == "linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    return platform.machine()


def run(args):
    import numpy as np

    options, case = CONFIG["devices"][args.device], CONFIG["case"]
    common = json.loads(FROZEN.read_text())
    score = {**common, **CONFIG}
    if args.adaptive_activation is not None:
        case = {**case, "name": f'{case["name"]}-{args.adaptive_activation}-scales'}
    methods = [*options["candidates"], *options["controls"]]
    gpu = None
    if args.device == "cuda":
        selected = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        gpu = subprocess.check_output(["nvidia-smi", "--id", selected, "--query-gpu=name,driver_version,memory.total",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
    sources = [PROTOCOL, Path(__file__), FROZEN, *(BENCHMARKS / name for name in
               ("compare_nexde.py", "matched.py", "matched_targets.py", "summarize_matched.py"))]
    emit({"kind": "metadata", "device": args.device, "platform": platform.platform(), "versions": versions(),
          "cpu": processor(), "gpu": gpu, "wheel": args.wheel.name, "wheel_sha256": verify_wheel(args.wheel),
          "files": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources},
          "adaptive_activation": args.adaptive_activation, "expression_activation": CONFIG.get("expression_activation"),
          "seeds": CONFIG["seeds"], "methods": methods, "load_average": os.getloadavg()})
    errors = 0
    with TemporaryDirectory(prefix="nexde-activation-replay-") as temp:
        for index, seed in enumerate(CONFIG["seeds"]):
            start = index % len(methods)
            order = methods[start:] + methods[:start]
            if index % 2:
                order.reverse()
            rows, gradients = {}, {}
            for method in order:
                path = Path(temp) / (method+".npy")
                start = perf_counter()
                command = [sys.executable, str(Path(__file__).resolve()), "--device", args.device, "--method", method,
                           "--seed", str(seed), "--started", repr(start), "--gradient", str(path)]
                if args.adaptive_activation is not None:
                    command.extend(("--adaptive-activation", args.adaptive_activation))
                if args.expression_activation:
                    command.append("--expression-activation")
                try:
                    output = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
                    if output.returncode:
                        raise RuntimeError(f"exit {output.returncode}: {output.stderr[-3600:]}")
                    result = json.loads(output.stdout)
                    gradients[method] = np.load(path, allow_pickle=False).astype("float64")
                except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
                    errors += 1
                    result = {"status": "error", "reason": str(error)}
                rows[method] = {**result, "kind": "result", "device": args.device, "case": case["name"], "seed": seed,
                                "method": method, "process_wall_s": perf_counter() - start}
                emit(rows[method])
            for candidate in options["candidates"]:
                for control in options["controls"]:
                    emit(_pair(rows[candidate], rows[control], gradients, case, score))
    emit({"kind": "complete", "errors": errors})
    return int(bool(errors))


def main():
    global CONFIG, PROTOCOL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=CONFIG["devices"], required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--adaptive-activation", choices=("shared", "layerwise"))
    parser.add_argument("--expression-activation", action="store_true", help="use a sine-plus-cubic first activation")
    parser.add_argument("--timeout", type=float, default=360.)
    parser.add_argument("--method", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--gradient", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.expression_activation:
        PROTOCOL = Path(__file__).with_name("expression-protocol.json")
        CONFIG = json.loads(PROTOCOL.read_text())
    if args.method is not None:
        emit(measure(args))
        return 0
    if args.wheel is None:
        parser.error("supply the installed nexde wheel")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
