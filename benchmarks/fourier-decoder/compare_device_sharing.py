"""Time whole-grid Fourier training with the installed wheel and independent controls."""

import argparse
from contextlib import ExitStack, nullcontext
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import compare as base
from compare_nexde import _pair, _versions, verify_wheel
from matched import emit
from matched_targets import host_peak, within_target

SINGLE = "native-single"
SHARED = "native-shared"
SPLIT_ARMS = (SINGLE, SHARED, "jax-single", "jax-shared")
ARMS = {"cpu-xla": SPLIT_ARMS, "cuda-shared": SPLIT_ARMS, "metal": (SINGLE, "mlx-single"),
        "cuda-xla": (SINGLE, "jax-single", "mlx-single")}
ACCURACY = {"field_error": base.TARGET}
MATCH = {"paired_relative_error_multiplier": 1.10, "paired_relative_error_floor": 1e-5,
         "final_loss_relative_tolerance": .05, "final_loss_absolute_tolerance": {"float64": 1e-12, "float32": 1e-8}}


class Native(base.Native):
    def __init__(self, side, train, expected, forcing, initial, device, dtype, shared, scope):
        from nexde import FourierOperator, Term, Trainer, field

        bounds = {key: (0, 2*np.pi) for key in ("x", "y")}
        self.model = FourierOperator(bounds, (side, side), base.CHANNELS, modes=base.MODES, width=base.WIDTH,
                                     layers=1, periodic=True, positional_encoding=False, activation="identity",
                                     decoder_width=base.WIDTH, differentiation="decoder", device=device,
                                     dtype=dtype, parameters=initial)
        self.backend = self.model.backend
        scope.enter_context(self.backend.scope())
        points = self.model.training_points(train)
        u = field()
        terms = (Term(points, u-u.d(0, 0)-u.d(1, 1)-forcing.ravel(), base.PHYSICS_WEIGHT),
                 Term(points, u-expected.ravel()))
        self.trainer = Trainer(self.model, terms, devices=[0, 1] if shared else None)


class CompiledJAX(base.Independent):
    """Use the independent spectral objective and a static, counted Adam loop."""

    def __init__(self, train, expected, forcing, initial, device, dtype, shared, scope):
        from nexde.backend import Backend

        self.backend = backend = Backend(device, dtype)
        scope.enter_context(backend.scope())
        jax, self.xp = backend.jax, backend.xp
        self.method, self.iteration = "jax", 0
        self.train = self.bind(train)
        batch = (self.train[0], backend.array(expected), backend.array(forcing))
        parameters = tuple(backend.array(p) for p in initial)
        zeros = tuple(self.xp.zeros_like(p) for p in parameters)
        self.state = parameters, zeros, zeros, self.xp.zeros((), dtype="int32")
        self.replicated = None

        def objective(params, inputs, targets, rhs):
            operator = copy(self)
            operator.train = (inputs, *self.train[1:])
            operator.expected, operator.forcing = targets, rhs
            return operator.loss(params)

        if shared:
            sharding = jax.sharding
            devices = jax.local_devices(backend="cpu" if device == "cpu-xla" else "cuda")
            mesh = sharding.Mesh(np.asarray(devices[:2]), ("sample",))
            full, split = sharding.PartitionSpec(), sharding.PartitionSpec("sample")
            self.replicated = sharding.NamedSharding(mesh, full)
            batch = jax.device_put(batch, sharding.NamedSharding(mesh, split))
            self.state = jax.device_put(self.state, self.replicated)
            local_objective = objective

            def reduce(params, inputs, targets, rhs):
                return jax.lax.pmean(local_objective(params, inputs, targets, rhs), "sample")

            shard_map = getattr(jax, "shard_map", None)
            if shard_map is None:
                from jax.experimental.shard_map import shard_map
            objective = shard_map(reduce, mesh=mesh, in_specs=(full, split, split, split), out_specs=full)
        # The transpose must include the mean of the local objectives.
        gradient = jax.value_and_grad(objective)
        self.batch = batch
        self.gradient = jax.jit(gradient, out_shardings=self.replicated)

        def fit_block(state, corrections, data):
            def step(previous, correction):
                params, m, v, count = previous
                _, grads = gradient(params, *data)
                m = tuple(.9*old + (1-.9)*g for old, g in zip(m, grads, strict=True))
                v = tuple(.999*old + (1-.999)*(g*g) for old, g in zip(v, grads, strict=True))
                params = tuple(p - correction[0]*a/(self.xp.sqrt(b)/correction[1]+1e-8)
                               for p, a, b in zip(params, m, v, strict=True))
                return (params, m, v, count+1), None

            return jax.lax.scan(step, state, corrections)[0]

        self.block = jax.jit(fit_block, out_shardings=self.replicated)

    def _primary(self, values):
        if self.replicated is None:
            return values

        def local(value):
            return next(shard.data for shard in value.addressable_shards if shard.device == self.backend.jax_device)

        return self.backend.jax.tree_util.tree_map(local, values)

    def inspect(self):
        loss, gradients = self._primary(self.gradient(self.state[0], *self.batch))
        return float(self.backend.host(loss)), tuple(self.backend.host(item) for item in gradients)

    def fit(self, steps, rate):
        updates = np.arange(self.iteration+1, self.iteration+steps+1)
        correction = self.backend.array(np.stack((rate/(1-.9**updates), np.sqrt(1-.999**updates)), axis=1))
        if self.replicated is not None:
            correction = self.backend.jax.device_put(correction, self.replicated)
        self.state = self.block(self.state, correction, self.batch)
        self.backend.evaluate(self.state)
        self.backend.synchronize()
        self.iteration = int(self.backend.host(self._primary(self.state[-1])))

    def prediction(self, values):
        p = self._primary(self.state[0])
        value = (self.xp.tanh(self.encode(p, self.bind(values)) @ p[-4] + p[-3]) @ p[-2] + p[-1])[..., 0]
        return self.backend.host(value)


class CompiledCUDAMLX(base.Independent):
    def __init__(self, side, train, expected, forcing, initial, scope):
        super().__init__(side, train, expected, forcing, initial, "cuda-mlx", "mlx", scope)
        xp = self.xp

        @xp.custom_function
        def combine(real, imag):
            return real + 1j*imag

        @combine.vjp
        def components(_primals, cotangent, _outputs):
            return xp.real(cotangent), xp.imag(cotangent)

        self._combine = combine

    def encode(self, parameters, bound):
        # Use an explicit transpose for the complex parameter packing. CUDA
        # MLX 0.32.5 cannot compile the implicit complex-to-real cast in AD.
        zero_mode = self._combine(parameters[4], self.xp.zeros_like(parameters[4]))
        modes = self._combine(parameters[5], parameters[6])
        packed = (*parameters[:4], zero_mode, modes, self.xp.zeros_like(modes), *parameters[7:])
        return super().encode(packed, bound)


def worker(args):
    steps = 4 if args.smoke else base.STEPS
    rng = np.random.default_rng(args.seed)
    train, expected, forcing = base.data(rng, args.side)
    held, reference, _ = base.data(rng, args.side+5)
    initial = base.weights(rng)
    device = "cuda-xla" if args.device == "cuda-shared" else args.device
    shared = args.arm.endswith("shared")
    with ExitStack() as scope:
        if args.arm.startswith("native"):
            fit = Native(args.side, train, expected, forcing, initial, device, args.dtype, shared, scope)
        elif args.arm.startswith("jax"):
            fit = CompiledJAX(train, expected, forcing, initial, device, args.dtype, shared, scope)
        elif device == "cuda-xla":
            fit = CompiledCUDAMLX(args.side, train, expected, forcing, initial, scope)
        else:
            fit = base.Independent(args.side, train, expected, forcing, initial, device, "mlx", scope)

        backend = fit.backend
        before, gradients = fit.inspect()
        gradient = np.concatenate([part.ravel() for part in gradients]).astype("float64")
        setup = perf_counter() - args.started
        times, checks, target = [], [], None
        for step in range(0, steps, base.BLOCK):
            start = perf_counter()
            fit.fit(min(steps-step, base.BLOCK), .012 if step < base.RATE_CHANGE else .003)
            backend.synchronize()
            times.append(perf_counter()-start)
            if fit.iteration % 100 == 0 or fit.iteration == steps:
                error = float(np.linalg.norm(fit.prediction(held)-reference)/np.linalg.norm(reference))
                check = {"updates": fit.iteration, "field_relative_l2": error, "field_relative_by_component": [error],
                         "coefficient_relative_error": {}}
                checks.append(check)
                if target is None and within_target(check, ACCURACY):
                    target = {**check, "elapsed_s": perf_counter()-args.started}
        after, _ = fit.inspect()
        backend.synchronize()
        total = perf_counter()-args.started
        if fit.iteration != steps or backend.dtype_name != args.dtype:
            raise RuntimeError(f"observed {fit.iteration} updates and dtype {backend.dtype_name}")
        if not np.isfinite([before, after, error]).all() or not np.isfinite(gradient).all():
            raise FloatingPointError("nonfinite loss, gradient, or held-out field error")

        count = 2 if shared else 1
        if backend.kind == "jax":
            family = "cpu" if device == "cpu-xla" else "cuda"
            devices = backend.jax.local_devices(backend=family)[:count]
            expected_platforms = {"cpu"} if family == "cpu" else {"gpu", "cuda"}
            if len(devices) != count or any(item.platform not in expected_platforms for item in devices):
                raise RuntimeError("the requested XLA devices are unavailable")
            active = [f"{item.platform}:{item.id} {item.device_kind}" for item in devices]
            peaks = [(item.memory_stats() or {}).get("peak_bytes_in_use") for item in devices]
        else:
            active = [str(backend.mlx_device)]
            peaks = [base.memory(backend)]
        np.save(args.gradient, gradient, allow_pickle=False)
        emit({"status": "ok", "route": backend.device, "dtype": backend.dtype_name, "active_devices": active,
              "steps": steps, "observed_updates": fit.iteration, "rows_per_device": [expected.size//count]*count,
              "heldout_rows": reference.size, "initial_loss": before, "final_loss": after, "setup_s": setup,
              "first_block_s": times[0], "warm_s": sum(times[1:]), "total_s": total, "block_times_s": times,
              "validation": checks, "time_to_target": target, "host_peak_rss_bytes": host_peak(),
              "per_device_peak_allocated_bytes": peaks})


def measure(args, arm, case, seed, gradient):
    side, dtype = case
    started = perf_counter()
    command = [sys.executable, __file__, "--worker", "--device", args.device, "--arm", arm, "--side", str(side),
               "--dtype", dtype, "--seed", str(seed), "--gradient", str(gradient), "--started", repr(started)]
    if args.smoke:
        command.append("--smoke")
    try:
        isolated = arm == "mlx-single" and args.device == "cuda-xla"
        cache = TemporaryDirectory(prefix="nexde-fourier-ptx-", dir=gradient.parent) if isolated else nullcontext()
        with cache as directory:
            env = dict(os.environ, MLX_PTX_CACHE_DIR=directory) if directory is not None else None
            run = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout, env=env)
        if run.returncode:
            raise RuntimeError(run.stderr[-4500:])
        row = json.loads(run.stdout)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        row = {"status": "error", "reason": str(error)}
    return {"kind": "result", "device": args.device, "case": f"grid-{side}-{dtype}", "side": side, "seed": seed,
            "method": arm, "process_wall_s": perf_counter()-started, **row}


def suite(args):
    arms = ARMS[args.device]
    cases = tuple((side, "float64" if args.device == "cpu-xla" else "float32") for side in (16, 32, 48))
    if args.device == "cpu-xla":
        cases += ((32, "float32"),)
    seeds = base.SEEDS
    if args.smoke:
        cases, seeds = cases[:1], seeds[:1]

    gpu = None
    if args.device.startswith("cuda"):
        count = 2 if args.device == "cuda-shared" else 1
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if len(set(visible)) != count or len(visible) != count or not all(uuid.startswith("GPU-") for uuid in visible):
            raise ValueError(f"select exactly {count} authorized NVIDIA GPU UUID(s) in CUDA_VISIBLE_DEVICES")
        gpu = [subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True, timeout=10).strip()
               for uuid in visible]
        os.environ["JAX_PLATFORMS"] = "cuda"
    elif args.device == "cpu-xla":
        os.environ.update(JAX_PLATFORMS="cpu",
                          XLA_FLAGS="--xla_force_host_platform_device_count=2 --xla_cpu_multi_thread_eigen=false")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", JAX_ENABLE_COMPILATION_CACHE="false",
                      CUDA_CACHE_DISABLE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0",
                      MLX_ENABLE_TF32="0", PYTORCH_ENABLE_MPS_FALLBACK="0")
    inputs = (Path(__file__), HERE/"compare.py", HERE/"DEVICE_SHARING_PLAN.md",
              HERE.parent/"compare_nexde.py", HERE.parent/"summarize_matched.py", HERE.parent/"matched_targets.py")
    emit({"kind": "metadata", "device": args.device, "system": platform.platform(), "load_average": os.getloadavg(),
          "gpu": gpu, "cases": cases, "seeds": seeds, "arms": arms, "gates": {**ACCURACY, **MATCH},
          "frozen_run": not args.smoke, "isolated_cuda_mlx_ptx_cache": args.device == "cuda-xla",
          "wheel": args.wheel.name, "wheel_sha256": verify_wheel(args.wheel),
          "versions": _versions(("nexde", "numpy", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin",
                                 "mlx", "mlx-cuda-12", "mlx-cuda-13")),
          "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}})
    errors = 0
    smoke_passed = True
    with TemporaryDirectory(prefix="nexde-fourier-devices-") as directory:
        for index, case in enumerate(cases):
            for seed in seeds:
                order = list(arms)
                random.Random(seed+index).shuffle(order)
                rows, directions = {}, {}
                for arm in order:
                    gradient = Path(directory)/f"{arm}.npy"
                    rows[arm] = row = measure(args, arm, case, seed, gradient)
                    emit(row)
                    if row["status"] == "ok":
                        directions[arm] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                native = (SINGLE, SHARED) if SHARED in rows else (SINGLE,)
                for arm in native:
                    for other in arms:
                        if other.startswith("native") and (arm != SHARED or other != SINGLE):
                            continue
                        pair = _pair(rows[arm], rows[other], directions, ACCURACY, MATCH, require_observed=True)
                        emit(pair)
                        smoke_passed &= bool(pair.get("initial_matched") and pair.get("same_updates"))
    emit({"kind": "complete", "trials": len(seeds)*len(cases)*len(arms), "errors": errors,
          **({"smoke_passed": smoke_passed} if args.smoke else {})})
    return bool(errors or (args.smoke and not smoke_passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=ARMS, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--timeout", type=float, default=360)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=(SINGLE, SHARED, "jax-single", "jax-shared", "mlx-single"))
    parser.add_argument("--side", type=int)
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gradient", type=Path)
    parser.add_argument("--started", type=float)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return 0
    if args.wheel is None:
        parser.error("supply the installed wheel with --wheel")
    return suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
