"""Match analytic Fourier decoder fitting against compiled independent controls."""

import argparse
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import compare_nexde as matched
from matched_targets import host_peak


SIDES = (16, 32)
SEEDS = (108427, 108433, 108439)
WIDTH = 6
MODES = 2
STEPS = 1500
BLOCK = 50
RATE_CHANGE = 1000
TARGET = .04
PHYSICS_WEIGHT = .02
CHANNELS = ("a",)
CANDIDATE = "nexde"
CONTROLS = {"cpu": "jax", "cpu-xla": "jax", "metal": "mlx", "cuda-mlx": "mlx", "cuda-xla": "jax"}


def data(rng, side):
    grid = np.linspace(0, 2*np.pi, side, endpoint=False)
    x, y = grid[None, :, None], grid[None, None, :]
    a, b = rng.uniform(.6, 1., (2, 4, 1, 1))
    phase_x, phase_y, offset = rng.uniform(-np.pi, np.pi, (3, 4, 1, 1))
    p = a * np.sin(x + phase_x) * np.cos(y + phase_y)
    q = .25*b * np.cos(2*x + offset)
    z = p + q
    z_x = a*np.cos(x + phase_x)*np.cos(y + phase_y) - .5*b*np.sin(2*x + offset)
    z_y = -a*np.sin(x + phase_x)*np.sin(y + phase_y)
    u = np.tanh(z + .1)
    slope = 1-u*u
    forcing = u + slope*(2*p+4*q+2*u*(z_x*z_x+z_y*z_y))
    return {"a": z}, u, forcing


def weights(rng):
    count = ((2*MODES+1)**2-1)//2
    shapes = ((1, WIDTH), (WIDTH,), (WIDTH, WIDTH), (WIDTH,), (WIDTH, WIDTH),
              (count, WIDTH, WIDTH), (count, WIDTH, WIDTH), (WIDTH, WIDTH), (WIDTH,), (WIDTH, 1), (1,))
    return tuple(np.zeros(shape) if len(shape)==1 else rng.uniform(-.3, .3, shape) for shape in shapes)


class Native:
    def __init__(self, side, train, expected, forcing, initial, device, scope):
        from nexde import FourierOperator, Term, Trainer, field

        bounds = {key: (0, 2*np.pi) for key in ("x", "y")}
        self.model = FourierOperator(bounds, (side, side), CHANNELS, modes=MODES, width=WIDTH, layers=1,
                                     periodic=True, positional_encoding=False, activation="identity",
                                     decoder_width=WIDTH, differentiation="decoder", device=device, parameters=initial)
        self.backend = self.model.backend
        scope.enter_context(self.backend.scope())
        points = self.model.training_points(train)
        u = field()
        terms = (Term(points, u-u.d(0, 0)-u.d(1, 1)-forcing.ravel(), PHYSICS_WEIGHT),
                 Term(points, u-expected.ravel()))
        self.trainer = Trainer(self.model, terms)

    @property
    def iteration(self):
        return self.trainer.iteration

    def fit(self, steps, rate):
        self.trainer.lr = rate
        self.trainer.fit(steps, record_every=steps)
        self.backend.synchronize()

    def inspect(self):
        return self.trainer.loss_and_gradient()

    def prediction(self, values):
        return self.model.predict_grid(values)[..., 0]


class TorchCPU:
    kind, device, dtype_name = "torch", "cpu", "float64"

    def __init__(self):
        import torch

        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        self.xp = torch

    def array(self, value):
        return self.xp.as_tensor(value, dtype=self.xp.float64)

    def host(self, value):
        return value.detach().numpy()

    def scope(self):
        return nullcontext()


class Independent:
    def __init__(self, side, train, expected, forcing, initial, device, method, scope):
        from nexde.backend import Backend

        self.backend = backend = (TorchCPU() if method == "physicsnemo" else
                                  Backend("cpu-xla" if device == "cpu" else device))
        scope.enter_context(backend.scope())
        self.xp = xp = backend.xp
        self.method, self.iteration = method, 0
        self.expected, self.forcing = backend.array(expected), backend.array(forcing)
        self.train = self.bind(train)
        parameters = tuple(backend.array(p) for p in initial)
        if method == "physicsnemo":
            from physicsnemo.nn.module.spectral_layers import fourier_derivatives

            self.state = parameters

            def spectral(value):
                return fourier_derivatives(value.movedim(-1, 1), [2*np.pi, 2*np.pi])

            self.physicsnemo = spectral
        else:
            self.state = parameters, tuple(xp.zeros_like(p) for p in parameters), tuple(xp.zeros_like(p) for p in parameters)
            gradient = (backend.jax.value_and_grad if method=="jax" else xp.value_and_grad)(self.loss)
            self.gradient = backend.compile(gradient, True)

            def step(state, correction):
                params, m, v = state
                _, grads = gradient(params)
                m = tuple(.9*state + .1*g for state,g in zip(m,grads,strict=True))
                v = tuple(.999*state + .001*(g*g) for state,g in zip(v,grads,strict=True))
                params = tuple(p - correction[0]*a/(xp.sqrt(b)/correction[1]+1e-8)
                               for p,a,b in zip(params,m,v,strict=True))
                return (params, m, v), None

            if method=="jax":
                self.block = backend.compile(lambda state, corrections: backend.jax.lax.scan(step, state, corrections)[0],
                                             True)
            else:
                self.step = backend.compile(lambda state, correction: step(state, correction)[0], True)

    def bind(self, values):
        field = self.backend.array(values["a"][..., None])
        n, m = field.shape[1:3]
        offsets = product(range(-MODES, MODES+1), repeat=2)
        positive = [(row, col) for row, col in offsets if col > 0 or (col == 0 and row > 0)]
        reflect = [i for i, (_, col) in enumerate(positive) if col == 0]
        bins = [(0, 0), *positive, *((-positive[i][0], 0) for i in reflect)]
        indices = [row % n*(m//2+1)+col for row,col in bins]
        xp = self.xp
        def ints(value):
            if self.method == "physicsnemo":
                return xp.as_tensor(value, dtype=xp.int64, device=field.device)
            return xp.array(value, dtype=xp.int32)

        return field, ints(indices), ints(reflect), len(positive)+1

    def encode(self, p, bound):
        xp = self.xp
        field, indices, reflect, width = bound
        values = field @ p[0] + p[1]
        dims = {"dim" if self.method=="physicsnemo" else "axes": (1, 2)}
        spectrum = xp.fft.rfftn(values, norm="ortho", **dims)
        packed = spectrum.reshape(values.shape[0], -1, WIDTH)
        kept = packed[:,indices[:width]]
        dc = p[4].to(kept.dtype) if self.method=="physicsnemo" else p[4].astype(kept.dtype)
        sources = xp.swapaxes(xp.swapaxes(kept[:,1:], 0, 1) @ (p[5] + 1j*p[6]), 0, 1)
        contents = xp.concatenate((kept[:,:1] @ dc, sources, xp.conj(sources[:,reflect])),axis=1)
        empty = xp.zeros_like(packed)
        if self.method=="physicsnemo":
            rendered = empty.index_copy(1, indices, contents)
        elif self.method=="jax":
            rendered = empty.at[:,indices].set(contents)
        else:
            rendered = empty.at[:,indices].add(contents)
        spectral = xp.fft.irfftn(rendered.reshape(spectrum.shape), s=values.shape[1:3], norm="ortho", **dims)
        return values @ p[2] + p[3] + spectral

    def loss(self, parameters):
        xp = self.xp
        latent = self.encode(parameters, self.train)
        inner, outer = parameters[-4], parameters[-2]
        hidden = xp.tanh(latent @ inner + parameters[-3])
        value = (hidden @ outer + parameters[-1])[...,0]
        n, m = latent.shape[1:3]
        if self.method=="physicsnemo":
            first, raw_second = self.physicsnemo(latent)
            d = tuple(block.movedim(1,-1) for block in first.split(WIDTH, dim=1))
            d2 = tuple(block.movedim(1,-1) for block in raw_second.split(WIDTH, dim=1))
        else:
            spectrum = xp.fft.rfftn(latent, axes=(1,2))
            kx, ky = np.fft.fftfreq(n, d=1/n), np.fft.rfftfreq(m, d=1/m)
            # rFFT uses the symmetric Nyquist cosine convention.
            frequencies = (kx.copy(), ky.copy())
            if n%2==0:
                frequencies[0][n//2] = 0
            if m%2==0:
                frequencies[1][-1] = 0
            multipliers = tuple(self.backend.array(k).reshape(shape) for k,shape in
                                zip(frequencies, ((1,n,1,1),(1,1,m//2+1,1)),strict=True))
            d = tuple(xp.fft.irfftn(spectrum*(1j*k), axes=(1,2), s=(n,m)) for k in multipliers)
            laplace = self.backend.array(-(kx[:,None]**2+ky[None,:]**2))[None,...,None]
            d2 = (xp.fft.irfftn(spectrum*laplace, axes=(1,2), s=(n,m)),)
        laplace = (((1-hidden*hidden)*(sum(d2) @ inner - 2*hidden*sum((part @ inner)**2 for part in d)))
                   @ outer)[...,0]
        residual = value - laplace - self.forcing
        return PHYSICS_WEIGHT*xp.mean(residual*residual)+xp.mean((value-self.expected)**2)

    def inspect(self):
        if self.method=="physicsnemo":
            p = tuple(value.detach().requires_grad_(True) for value in self.state)
            loss = self.loss(p)
            grads = self.xp.autograd.grad(loss, p)
        else:
            loss, grads = self.gradient(self.state[0])
        return float(self.backend.host(loss)), tuple(self.backend.host(g) for g in grads)

    def fit(self, steps, rate):
        if self.method=="physicsnemo":
            if not hasattr(self, "optimizer"):
                self.state = tuple(self.xp.nn.Parameter(p) for p in self.state)
                self.optimizer = self.xp.optim.Adam(self.state, lr=rate)
            for group in self.optimizer.param_groups:
                group["lr"] = rate
            for _ in range(steps):
                self.optimizer.zero_grad(set_to_none=True)
                self.loss(self.state).backward()
                self.optimizer.step()
            self.iteration = int(self.optimizer.state[self.state[0]]["step"].item())
            return
        updates = np.arange(self.iteration+1, self.iteration+steps+1)
        correction = self.backend.array(np.stack((rate/(1-.9**updates), np.sqrt(1-.999**updates)), axis=1))
        if self.method=="jax":
            self.state = self.block(self.state, correction)
        else:
            for i in range(steps):
                self.state = self.step(self.state, correction[i])
                if (i+1)%8==0:
                    self.xp.async_eval(self.state)
        self.backend.evaluate(self.state)
        self.backend.synchronize()
        self.iteration += steps

    def prediction(self, values):
        p = self.state if self.method=="physicsnemo" else self.state[0]
        value = (self.xp.tanh(self.encode(p, self.bind(values)) @ p[-4] + p[-3]) @ p[-2] + p[-1])[...,0]
        return self.backend.host(value)


def memory(backend):
    if backend.kind=="jax":
        return (backend.jax_device.memory_stats() or {}).get("peak_bytes_in_use")
    if backend.kind=="mlx":
        return backend.xp.get_peak_memory()
    if backend.device.startswith("cuda"):
        return backend.xp.cuda.max_memory_allocated(backend.device)
    return None


def worker(args):
    rng = np.random.default_rng(args.seed)
    train, expected, forcing = data(rng, args.side)
    held, reference, _ = data(rng, args.side+5)
    initial = weights(rng)
    with ExitStack() as scope:
        params = (args.side, train, expected, forcing, initial, args.device)
        arm = (Native(*params, scope) if args.method==CANDIDATE else
               Independent(*params, args.method, scope))
        before, gradients = arm.inspect()
        gradient = np.concatenate([p.ravel() for p in gradients]).astype("float64")
        setup = perf_counter() - args.started
        times, validation, target = [], [], None
        norm = np.linalg.norm(reference)
        for step in range(0, args.steps, BLOCK):
            start = perf_counter()
            arm.fit(min(args.steps-step,BLOCK), .012 if step<RATE_CHANGE else .003)
            times.append(perf_counter()-start)
            if arm.iteration%100==0 or arm.iteration==args.steps:
                error = float(np.linalg.norm(arm.prediction(held)-reference)/norm)
                result = {"updates": arm.iteration, "field_relative_l2": error}
                validation.append(result)
                if error <= TARGET and target is None:
                    target = {**result,"elapsed_s":perf_counter()-args.started}
        after, _ = arm.inspect()
        spent = perf_counter()-args.started
        assert arm.iteration == args.steps
        assert np.isfinite([before,after,error]).all() and np.isfinite(gradient).all()
        np.save(args.gradient,gradient,allow_pickle=False)
        print(json.dumps(dict(status="ok", case=args.side, seed=args.seed, method=args.method,
                              observed_updates=arm.iteration, initial_loss=before, final_loss=after,
                              total_s=spent, warm_s=sum(times[1:]), setup_s=setup,
                              validation=validation, time_to_target=target, float_dtype=arm.backend.dtype_name,
                              host_peak_rss_bytes=host_peak(), device_peak_allocated_bytes=memory(arm.backend)),
                         allow_nan=False))


def measure(args, side, seed, method, path):
    command = [sys.executable, __file__, "--worker", "--device", args.device, "--side", str(side), "--seed", str(seed),
               "--method", method, "--gradient", str(path), "--steps", str(args.steps)]
    start = perf_counter()
    try:
        process = subprocess.run([*command,"--started",repr(start)],capture_output=True,text=True,timeout=180)
        if process.returncode != 0:
            raise RuntimeError(process.stderr[-3000:])
        return {"kind":"result", **json.loads(process.stdout)}
    except (subprocess.TimeoutExpired, ValueError, RuntimeError) as error:
        return dict(kind="result",status="error",case=side,seed=seed,method=method,reason=str(error))


def compare(candidate, control, gradients):
    row = {"kind":"pair", "case":candidate["case"], "seed":candidate["seed"], "comparator":control["method"],
           "qualified":False}
    if candidate["status"]!= "ok" or control["status"]!="ok":
        return row
    ours, theirs = gradients[CANDIDATE], gradients[control["method"]]
    grad = float(np.linalg.norm(ours-theirs)/np.linalg.norm(theirs))
    init_delta = abs(candidate["initial_loss"]/control["initial_loss"]-1)
    a,b = candidate["validation"][-1]["field_relative_l2"],control["validation"][-1]["field_relative_l2"]
    dtype = candidate["float_dtype"]
    initial_limit = 1e-8 if dtype=="float64" else 8e-5
    loss = (candidate["final_loss"] <= control["final_loss"]+max(.05*control["final_loss"], 1e-12 if dtype=="float64" else 1e-8))
    eligible = (grad<=initial_limit and init_delta<=initial_limit and max(a,b)<=TARGET and a<=1.1*b+1e-5
                and loss and candidate["observed_updates"]==control["observed_updates"]==STEPS
                and dtype==control["float_dtype"])
    return {**row,"qualified":bool(eligible),"initial_loss_delta":init_delta,"gradient_delta":grad,"matched_loss":loss,
            "total_ratio":candidate["total_s"]/control["total_s"],"warm_ratio":candidate["warm_s"]/control["warm_s"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=(*CONTROLS,"physicsnemo-cpu"), required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--side", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method")
    parser.add_argument("--gradient", type=Path)
    parser.add_argument("--started", type=float)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if args.worker:
        if args.device == "physicsnemo-cpu":
            args.device = "cpu"
        worker(args)
        return 0
    if args.wheel is None or args.steps != STEPS:
        parser.error(f"provide the installed wheel and use the frozen {STEPS}-update budget")
    if args.device.startswith("cuda"):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible.startswith("GPU-") or "," in visible:
            parser.error("select one physical NVIDIA GPU by UUID")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0",
                      MLX_ENABLE_TF32="0", PYTORCH_ENABLE_MPS_FALLBACK="0")
    control = CONTROLS.get(args.device, "physicsnemo")
    if control=="physicsnemo" and version("nvidia-physicsnemo")!="2.3.0":
        parser.error("install the recorded PhysicsNeMo 2.3.0 comparator")
    path = Path(__file__)
    versions = {}
    for package in ("numpy","nexde","jax","jaxlib","mlx","nvidia-physicsnemo","torch"):
        try:
            versions[package]=version(package)
        except PackageNotFoundError:
            continue
    plan = [(side,seed) for side in SIDES for seed in SEEDS]
    matched.emit(dict(kind="metadata",device=args.device,plan=plan,steps=STEPS,methods=[CANDIDATE,control],
                      platform=platform.platform(), load_average=os.getloadavg(), target=TARGET,
                      versions=versions,source_sha256=sha256(path.read_bytes()).hexdigest(),
                      wheel=args.wheel.name,wheel_sha256=matched.verify_wheel(args.wheel)))
    errors = 0
    with TemporaryDirectory(prefix="nexde-decoder-") as temporary:
        for i,(side,seed) in enumerate(plan):
            arms = (CANDIDATE,control) if i%2==0 else (control,CANDIDATE)
            results, gradients = {}, {}
            for method in arms:
                path = Path(temporary, method+".npy")
                row = measure(args,side,seed,method,path)
                if row["status"]=="ok":
                    gradients[method] = np.load(path,allow_pickle=False)
                else:
                    errors += 1
                results[method] = row
                matched.emit(row)
            matched.emit(compare(results[CANDIDATE],results[control],gradients))
    matched.emit(dict(kind="complete",trials=2*len(plan),errors=errors))
    return int(errors>0)


if __name__=="__main__":
    raise SystemExit(main())
