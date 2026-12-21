"""Installed-package, paired CPU benchmark. See autodiff-protocol.md."""
from __future__ import annotations

import os

for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "TORCHINDUCTOR_COMPILE_THREADS"):
    os.environ[name] = "1"

from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

import nexde as nx

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEEDS = [7, 19, 41]
STEPS = 80
COMPILERS = {}


def pointwise(x):
    return (x.sin()*x.tanh() + x*x).square().mean()


def residual(x, w, b, v):
    return (((x@w + b).tanh()@v) + x).square().mean()


def arrays(result):
    return [a.detach().numpy().copy() if isinstance(a, torch.Tensor) else
            a.numpy() if isinstance(a, nx.Tensor) else np.array(a) for a in result]


def compiled(fn, argnums):
    key = fn, argnums
    if key not in COMPILERS:
        COMPILERS[key] = torch.compile(torch.func.grad_and_value(fn, argnums=argnums),
                                       dynamic=False, fullgraph=True)
    return COMPILERS[key]


def tensor_trial(route, fn, inputs):
    start = perf_counter()
    if route == "nexde":
        program = nx.compile_value_and_grad(fn, *inputs)

        def call():
            value, bars = program(*inputs)
            return value, *bars
    elif route == "nexde-eager":
        params = tuple(map(nx.Tensor, inputs))

        def call():
            value = fn(*params)
            return value, *nx.grad(value, params)
    else:
        params = tuple(torch.from_numpy(a).requires_grad_(route == "torch") for a in inputs)
        if route == "torch":
            def call():
                value = fn(*params)
                return value, *torch.autograd.grad(value, params)
        else:
            program = compiled(fn, tuple(range(len(params))))

            def call():
                bars, value = program(*params)
                return value, *bars
    result = call()
    first = perf_counter()-start
    for _ in range(3):
        call()
    blocks = []
    for _ in range(9):
        start = perf_counter()
        for _ in range(50):
            call()
        blocks.append((perf_counter()-start)/50)
    return dict(first=first, warm=median(blocks), blocks=blocks, value=float(arrays(result[:1])[0])), arrays(result)


class Skip(nx.Module):
    def __init__(self, weights):
        self.w, self.b, self.v, self.c = map(nx.Parameter, weights)

    def forward(self, x):
        return residual_field(x, self.w, self.b, self.v, self.c)


def residual_field(x, w, b, v, c):
    return (x@w + b).tanh()@v + c + .1*x


def compiled_loss(params, x):
    def field(z):
        return residual_field(z, *params)

    def first(z):
        return torch.func.jvp(field, (z,), (torch.ones_like(z),))[1]

    second = torch.func.jvp(first, (x,), (torch.ones_like(x),))[1]
    return (second+x.sin()).square().mean() + (field(x)-x.sin()).square().mean()


def torch_loss(params, x):
    y = residual_field(x, *params)
    d = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    dd = torch.autograd.grad(d.sum(), x, create_graph=True)[0]
    loss = (dd+x.sin()).square().mean() + (y-x.sin()).square().mean()
    return torch.autograd.grad(loss, params), loss


def solver_trial(route, weights, points, held, seed):
    start = perf_counter()
    if route.startswith("nexde"):
        solver = nx.solver_1d((0, 1), "D(u,x,x)+sin(x)", model=Skip(weights),
                              train_generator=lambda request: points,
                              validation_generator=lambda request: held,
                              additional_loss=lambda ctx: (ctx.fields["u"]-ctx.coords["x"].sin()).square().mean(),
                              backend="native" if route == "nexde" else "torch",
                              training=dict(seed=seed, interior=len(points), validation=len(held),
                                            lr=.003, dtype="float64", record_every=STEPS))
        fit = solver.fit(STEPS)

        def snapshot():
            loss, bars = fit.trainer.loss_and_gradient()
            return [np.asarray(loss), fit(held), *fit.model.host_parameters(), *arrays(bars)]

        def advance():
            fit.trainer.fit(STEPS, record_every=STEPS)
    else:
        params = tuple(torch.nn.Parameter(torch.from_numpy(a.copy()), requires_grad=route == "torch") for a in weights)
        x = torch.from_numpy(points).requires_grad_(route == "torch")
        test = torch.from_numpy(held)
        opt = torch.optim.Adam(params, lr=.003, betas=(.9, .999), eps=1e-8)
        compute = torch_loss if route == "torch" else compiled(compiled_loss, 0)

        def snapshot():
            bars, loss = compute(params, x)
            return arrays([loss, residual_field(test, *params), *params, *bars])

        def advance():
            for _ in range(STEPS):
                bars, _ = compute(params, x)
                for t, g in zip(params, bars, strict=True):
                    t.grad = g.detach()
                opt.step()

        advance()
    first = snapshot()
    total = perf_counter()-start
    start = perf_counter()
    advance()
    warm = perf_counter()-start
    second = snapshot()
    return dict(first=total, warm=warm, loss=float(first[0]), warm_loss=float(second[0]),
                rmse=float(np.mean((first[1]-np.sin(held))**2)**.5),
                warm_rmse=float(np.mean((second[1]-np.sin(held))**2)**.5)), first+second


def benchmark(output):
    if output.exists():
        raise FileExistsError(output)
    protocol = Path(__file__).with_name("autodiff-protocol.md")
    records = []
    metadata = dict(python=platform.python_version(), system=platform.platform(), nexde=nx.__version__,
                    numpy=np.__version__, torch=torch.__version__, threads=torch.get_num_threads(),
                    protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),
                    script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), records=records)
    for case, lengths in [("pointwise", (128, 4096)), ("residual", (128, 4096)), ("pinn", (128, 1024, 4096))]:
        for n in lengths:
            routes = ["torch", "nexde", "inductor", "nexde-torch" if case == "pinn" else "nexde-eager"]
            for i, seed in enumerate(SEEDS):
                rng = np.random.default_rng(seed)
                if case == "pinn":
                    weights = [rng.uniform(-.5, .5, (1, 16)), np.zeros(16),
                               rng.uniform(-.5, .5, (16, 1)), np.zeros(1)]
                    args = weights, (np.arange(n)[:, None]+.5)/n, np.linspace(0., 1., 257)[:, None], seed
                elif case == "pointwise":
                    args = pointwise, (rng.normal(size=(n, 8)),)
                else:
                    args = residual, tuple(rng.normal(scale=.3, size=s) for s in [(n, 4), (4, 16), (16,), (16, 4)])
                results = {}
                for route in routes[i:]+routes[:i]:
                    try:
                        times, result = (solver_trial if case == "pinn" else tensor_trial)(route, *args)
                        results[route] = times, result
                    except Exception as error:
                        if route != "inductor":
                            raise
                        print(case, n, route, type(error).__name__, str(error)[:180], flush=True)
                        records.append(dict(case=case, n=n, seed=seed, route=route, failed=type(error).__name__))
                ref = results["torch"][1]
                for route, (times, result) in results.items():
                    for a, b in zip(result, ref, strict=True):
                        assert np.isfinite(a).all()
                        np.testing.assert_allclose(a, b, rtol=2e-7, atol=2e-9)
                    error = max(float(np.max(np.abs(a-b))) for a, b in zip(result, ref, strict=True))
                    records.append(dict(case=case, n=n, seed=seed, route=route, max_difference=error, **times))
                output.write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
            rows = [r for r in records if r["case"] == case and r["n"] == n and "failed" not in r]
            print(case, n, {route: round(median(r["warm"] for r in rows if r["route"] == route)*1e6, 2)
                             for route in routes if any(r["route"] == route for r in rows)}, flush=True)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
