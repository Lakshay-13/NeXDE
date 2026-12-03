"""Pair installed tensor residuals with direct compiled autodiff on a complex isometry."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import sqrt
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter


SEEDS = (100743, 100747, 100769)
POINTS = (128, 1024)
STEPS = 1300
BLOCK = 50
SCHEDULE = {0: .012, 950: .003, 1150: .00075}
FIELD_TARGET = .0002
FINAL_FIELD_LIMIT = .00003
FINAL_LOSS_LIMIT = 5e-8
FIELD_DELTA_FLOOR = 2e-6
LOSS_DELTA_FLOOR = 2e-8
ARMS = {"cpu": ("tensor", "scalar", "jax"),
        "metal": ("tensor", "scalar", "mlx"),
        "cuda": ("tensor", "scalar", "mlx", "jax")}
OFFSETS = (.17, -.11, .29, .04)
SLOPES = (.41, .22, -.31, .28)
JUMP = ((0., .4, -.2), (-.3, 0., .15), (.17, .24, 0.))


def direct_chart(xp, z):
    a, b, c, d = (z[:, i] for i in range(4))
    norm = xp.sqrt(1 + a*a + b*b + c*c + d*d)
    scale = 1 / (norm*(1+norm))
    real, imag = -scale*(a*c+b*d), -scale*(a*d-b*c)
    zero = xp.zeros_like(a)
    entries = (1-scale*(a*a+b*b), zero, real, imag, real, -imag,
               1-scale*(c*c+d*d), zero, a/norm, b/norm, c/norm, d/norm)
    return xp.stack(entries, axis=1).reshape(-1, 3, 2, 2)


def independent_target(points, np):
    features = np.array(OFFSETS) + points * np.array(SLOPES)
    z = features[:, ::2] + 1j * features[:, 1::2]
    raw = np.concatenate((np.broadcast_to(np.eye(2), (len(z), 2, 2)), z[:, None, :]), axis=1)
    values, axes = np.linalg.eigh(raw.conj().swapaxes(-1, -2) @ raw)
    return raw @ (axes / np.sqrt(values[:, None, :])) @ axes.conj().swapaxes(-1, -2)


class Native:
    def __init__(self, method, device, dtype, weights, points):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
        from structured_matrix_ode import FIELDS, equations, isometry
        from nexde import HardConstraint, MLP, Term, Trainer, coordinate, field

        axis = coordinate(0)
        symbols = {name: field(i) for i, name in enumerate(FIELDS)}
        symbols["t"] = axis
        head = isometry(*(symbols[name] for name in FIELDS))
        self.head = head
        route = {"cpu": "cpu", "metal": "metal", "cuda": "cuda-mlx"}[device]
        self.model = MLP((1, 4), device=route, dtype=dtype, parameters=weights,
                         hard_constraints=tuple(HardConstraint(i, start, axis) for i, start in enumerate(OFFSETS)))
        backend = self.model.backend
        assert backend.device == route and backend.dtype_name == dtype
        self.runtime = backend.kind
        if backend.kind == "mlx":
            backend.xp.reset_peak_memory()
            self.peak = backend.xp.get_peak_memory
        else:
            self.peak = lambda: None
        if method == "tensor":
            objective = equations(symbols)
        else:
            exact = isometry(*(left + slope*axis for left, slope in zip(OFFSETS, SLOPES, strict=True)))
            difference = [[[head[i, j, k]-exact[i, j, k] for k in range(2)] for j in range(2)] for i in range(3)]
            objective = tuple(difference[i][j][k].d(0) +
                              sum(JUMP[i][s]*difference[s][j][k] for s in range(3) if JUMP[i][s])
                              for i in range(3) for j in range(2) for k in range(2))
        self.trainer = Trainer(self.model, (Term(points, objective),))

    def fit(self, count, rate):
        self.trainer.lr = rate
        self.trainer.fit(count, record_every=count)

    def inspect(self):
        return self.trainer.loss_and_gradient()

    def predict(self, points):
        return self.head.evaluate(self.model, points)


class Autodiff:
    def __init__(self, method, device, dtype, weights, points, np):
        if method == "jax":
            import jax
            import jax.numpy as xp

            ordinal = jax.devices("cpu" if device == "cpu" else "gpu")[0]
            jax.config.update("jax_enable_x64", dtype == "float64")
            jax.config.update("jax_default_matmul_precision", "highest")
            jax.config.update("jax_default_device", ordinal)
            self.eval = jax.block_until_ready
            self.compile = jax.jit
            autodiff = jax
            self.peak = (lambda: ordinal.memory_stats().get("peak_bytes_in_use")) if device == "cuda" else lambda: None
            eval_one, asynchronous = False, None
        else:
            import mlx.core as xp

            assert xp.is_available(xp.gpu)
            xp.set_default_device(xp.gpu)
            xp.reset_peak_memory()
            self.eval = xp.eval
            self.compile = xp.compile
            autodiff = xp
            self.peak = xp.get_peak_memory
            eval_one, asynchronous = True, getattr(xp, "async_eval", None)
        self.runtime, self.numpy = method, np
        precision = getattr(xp, dtype)
        self.array = lambda values: xp.array(values, dtype=precision)
        source, slopes, couplings = map(self.array, (OFFSETS, SLOPES, JUMP))
        train = self.array(points)
        state = tuple(map(self.array, weights))
        zeros = tuple(xp.zeros_like(w) for w in state)
        self.state, self.count = (state, zeros, zeros), 0

        def fields(parameters, x):
            return direct_chart(xp, source + x*(x @ parameters[0] + parameters[1]))

        def directional(function):
            primal, tangent = autodiff.jvp(function, (train,), (xp.ones_like(train),))
            return (primal[0], tangent[0]) if eval_one else (primal, tangent)

        target, exact_direction = directional(lambda t: direct_chart(xp, source+t*slopes))

        def objective(parameters):
            head, direction = directional(lambda t: fields(parameters, t))
            delta = (head-target).reshape(-1, 3, 4)
            error = direction-exact_direction + (couplings @ delta).reshape(head.shape)
            return xp.sum(xp.mean(error*error, axis=0))

        inspect = autodiff.value_and_grad(objective)
        self.predictor = self.compile(fields)

        def step(state, correction):
            params, old_m, old_v = state
            loss, grad = inspect(params)
            m = tuple(.9*p+(1-.9)*g for p, g in zip(old_m, grad, strict=True))
            v = tuple(.999*p+(1-.999)*(g*g) for p, g in zip(old_v, grad, strict=True))
            theta = tuple(w-correction[0]*a/(xp.sqrt(b)/correction[1]+1e-8)
                          for w, a, b in zip(params, m, v, strict=True))
            return (theta, m, v), loss, grad

        if eval_one:
            advance = self.compile(step)

            def fit(corrections, count):
                for start in range(0, count, 8):
                    old = self.state
                    for row in corrections[start:start + 8]:
                        self.state, _, _ = advance(self.state, self.array(row))
                    if asynchronous is not None:
                        asynchronous(self.state)
                        self.eval(old)
                    else:
                        self.eval(self.state)
                self.eval(self.state)

            self.evaluate_loss = inspect
        else:
            def block(state, corrections, count):
                initial = state, xp.zeros_like(corrections[0, 0]), state[1]

                def advance(carry, item):
                    idx, corr = item
                    out = autodiff.lax.cond(idx < count, lambda value: step(value[0], corr), lambda value: value, carry)
                    return out, None

                return autodiff.lax.scan(advance, initial, (xp.arange(BLOCK), corrections))[0]

            advance = self.compile(block)
            inspection = self.array([[0., 1.]] * BLOCK)

            def fit(corrections, count):
                self.state, _, _ = advance(self.state, self.array(corrections), count)
                self.eval(self.state)

            def evaluate_loss(_params):
                _, loss, gradient = advance(self.state, inspection, 1)
                return loss, gradient

            self.evaluate_loss = evaluate_loss
        self.advance = fit
        self.eval((self.state, target, exact_direction))

    def inspect(self):
        loss, gradients = self.evaluate_loss(self.state[0])
        self.eval((loss, gradients))
        return float(self.numpy.asarray(loss)), tuple(self.numpy.asarray(value) for value in gradients)

    def fit(self, count, rate):
        values = [(rate / (1-.9**i), sqrt(1-.999**i)) for i in range(self.count+1, self.count+count+1)]
        self.advance(values, count)
        self.count += count

    def predict(self, points):
        value = self.predictor(self.state[0], self.array(points))
        self.eval(value)
        return self.numpy.asarray(value)


def worker(args):
    import numpy as np

    rng = np.random.default_rng(args.seed)
    weights = (.23*rng.normal(size=(1, 4)), .23*rng.normal(size=(4,)))
    train = rng.uniform(.004, .996, (args.points, 1))
    heldout = np.random.default_rng(411487).uniform(.011, .989, (129, 1))
    reference = independent_target(heldout, np)
    norm = np.linalg.norm(reference)
    dtype = "float64" if args.device == "cpu" else "float32"
    fit = (Native(args.method, args.device, dtype, weights, train) if args.method in ("tensor", "scalar")
           else Autodiff(args.method, args.device, dtype, weights, train, np))
    first_loss, gradient = fit.inspect()
    setup = perf_counter()-args.started
    validate, blocks, first, rate = [], [], None, None
    for step in range(0, STEPS, BLOCK):
        rate = SCHEDULE.get(step, rate)
        begin = perf_counter()
        fit.fit(BLOCK, rate)
        blocks.append(perf_counter()-begin)
        planes = fit.predict(heldout)
        estimate = planes[..., 0].astype(np.float64) + 1j*planes[..., 1].astype(np.float64)
        error = float(np.linalg.norm(estimate-reference)/norm)
        report = {"updates": step+BLOCK, "field_relative_l2": error, "elapsed_s": perf_counter()-args.started}
        if first is None and error <= FIELD_TARGET:
            first = report
        validate.append(report)
    loss, _ = fit.inspect()
    total = perf_counter()-args.started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return {"status": "ok", "dtype": dtype, "runtime": fit.runtime, "initial_loss": first_loss,
            "initial_gradient": np.concatenate([value.ravel() for value in gradient]).tolist(),
            "final_loss": loss, "validation": validate, "first_target": first, "setup_s": setup,
            "warm_s": sum(blocks[1:]), "block_seconds": blocks, "total_s": total,
            "host_peak_bytes": peak, "device_peak_bytes": fit.peak()}


def compare(a, b, np):
    method = b["method"]
    if a["status"] != "ok" or b["status"] != "ok":
        return {"control": method, "qualified": False, "both_completed": False}
    p, q = (np.asarray(r["initial_gradient"]) for r in (a, b))
    init_gradient = float(np.linalg.norm(p-q)/np.linalg.norm(q))
    init_loss = abs(a["initial_loss"]/b["initial_loss"]-1)
    tol = 1e-10 if a["dtype"] == "float64" else 2e-5
    fields = [r["validation"][-1]["field_relative_l2"] for r in (a, b)]
    losses = [r["final_loss"] for r in (a, b)]
    target = (None if a["first_target"] is None or b["first_target"] is None else
              a["first_target"]["elapsed_s"]/b["first_target"]["elapsed_s"])
    qualified = (max(init_gradient, init_loss) < tol and max(fields) <= FINAL_FIELD_LIMIT
                 and max(losses) <= FINAL_LOSS_LIMIT and abs(fields[0]-fields[1]) <= max(FIELD_DELTA_FLOOR, .2*min(fields))
                 and abs(losses[0]-losses[1]) <= max(LOSS_DELTA_FLOOR, .2*min(losses)) and target is not None)
    return {"control": method, "both_completed": True, "qualified": qualified, "initial_gradient_delta": init_gradient,
            "initial_loss_delta": init_loss, "total_ratio": a["total_s"]/b["total_s"],
            "warm_ratio": a["warm_s"]/b["warm_s"], "target_ratio": target}


def emit(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def run(args):
    import numpy as np

    source = Path(__file__).resolve()
    paths = (source, source.parents[1] / "examples" / "structured_matrix_ode.py")
    methods = ARMS[args.device]
    wheel_hash = sha256(args.wheel.read_bytes()).hexdigest()
    assert f"nexde-{version('nexde')}-" in args.wheel.name
    runtimes = {k: version(k) for k in ("numpy", "nexde", *[p for p in ("mlx", "jax") if p in methods])}
    emit({"kind": "metadata", "device": args.device, "methods": methods, "sizes": POINTS, "seeds": SEEDS,
          "steps": STEPS, "block": BLOCK, "rates": SCHEDULE, "field_target": FIELD_TARGET,
          "final_field_limit": FINAL_FIELD_LIMIT, "final_loss_limit": FINAL_LOSS_LIMIT,
          "field_delta_floor": FIELD_DELTA_FLOOR, "loss_delta_floor": LOSS_DELTA_FLOOR, "versions": runtimes,
          "wheel_sha256": wheel_hash, "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}})
    errors = count = 0
    for i, points in enumerate(POINTS):
        for j, seed in enumerate(SEEDS):
            rotate = (i+j) % len(methods)
            order = methods[rotate:] + methods[:rotate]
            if i % 2:
                order = order[::-1]
            results = {}
            for method in order:
                cmd = [sys.executable, str(source), "--worker", "--device", args.device, "--method", method,
                       "--points", str(points), "--seed", str(seed), "--started", repr(perf_counter())]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    if proc.returncode:
                        raise RuntimeError(f"worker exit {proc.returncode}\n{proc.stderr[-3000:]}")
                    row = json.loads(proc.stdout)
                except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
                    row = {"status": "error", "reason": str(error)}
                    errors += 1
                record = {"kind": "result", "device": args.device, "method": method,
                          "points": points, "seed": seed, **row}
                emit(record)
                results[method] = record
                count += 1
            for method in methods[1:]:
                emit({"kind": "pair", "device": args.device, "points": points, "seed": seed,
                      **compare(results["tensor"], results[method], np)})
    emit({"kind": "complete", "trials": count, "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", JAX_ENABLE_COMPILATION_CACHE="false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=ARMS, required=True)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method")
    parser.add_argument("--points", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--started", type=float)
    options = parser.parse_args()
    if options.worker:
        emit(worker(options))
    else:
        sys.exit(run(options))
