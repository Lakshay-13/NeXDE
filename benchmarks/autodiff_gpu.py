"""Run the float32 GPU supplement. Requires PyTorch and the selected MLX runtime."""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

from autodiff import (np, torch, nx, Skip, torch_loss, residual_field, STEPS, SEEDS,
                      Path, platform, sys, json, perf_counter, sha256)
from importlib.metadata import version


def run(route, target, points, held, weights, seed):
    if route == "torch":
        device = "mps" if target == "metal" else "cuda"
        sync = torch.mps.synchronize if device == "mps" else torch.cuda.synchronize
        sync()
        start = perf_counter()
        x = torch.tensor(points, device=device, requires_grad=True)
        test = torch.tensor(held, device=device)
        params = tuple(torch.nn.Parameter(torch.tensor(w, device=device)) for w in weights)
        opt = torch.optim.Adam(params, lr=.003, fused=True if device == "cuda" else None)

        def evaluate():
            bars, loss = torch_loss(params, x)
            result = (loss, residual_field(test, *params), *params, *bars)
            return [a.detach().cpu().numpy().copy() for a in result]

        def advance():
            for _ in range(STEPS):
                grads, _ = torch_loss(params, x)
                for t, g in zip(params, grads, strict=True):
                    t.grad = g
                opt.step()

        advance()
    else:
        import mlx.core as mx
        assert mx.metal.is_available() if target == "metal" else mx.cuda.is_available()
        mx.synchronize(mx.gpu)
        start = perf_counter()
        fit = nx.solver_1d((0, 1), "D(u,x,x)+sin(x)", model=Skip(weights),
                           train_generator=lambda request: points, validation_generator=lambda request: held,
                           additional_loss=lambda c: (c.fields["u"]-c.coords["x"].sin()).square().mean(),
                           training=dict(seed=seed, device=target, interior=len(points), validation=len(held),
                                         lr=.003, dtype="float32", record_every=STEPS)).fit(STEPS)
        assert fit.report["device"] == target and fit.report["dtype"] == "float32"
        sync = fit.model.backend.synchronize

        def evaluate():
            loss, bars = fit.trainer.loss_and_gradient()
            return [np.asarray(loss), fit(held), *fit.model.host_parameters(), *bars]

        def advance():
            fit.trainer.fit(STEPS, record_every=STEPS)

    initial = evaluate()
    sync()
    total = perf_counter()-start
    sync()
    start = perf_counter()
    advance()
    sync()
    warm = perf_counter()-start
    second = evaluate()
    sync()
    return dict(first=total, warm=warm, loss=float(initial[0]), warm_loss=float(second[0]),
                rmse=float(np.mean((initial[1]-np.sin(held))**2)**.5),
                warm_rmse=float(np.mean((second[1]-np.sin(held))**2)**.5)), initial+second


def benchmark(target, output):
    assert target in ("metal", "cuda-mlx") and not output.exists()
    if target == "cuda-mlx":
        torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    protocol = Path(__file__).with_name("autodiff-gpu-protocol.md")
    data = dict(device=target, hardware=torch.cuda.get_device_name() if target == "cuda-mlx" else platform.machine(),
                system=platform.platform(), torch=torch.__version__, numpy=np.__version__,
                mlx=version("mlx"), nexde=nx.__version__, python=platform.python_version(),
                protocol_sha256=sha256(protocol.read_bytes()).hexdigest(),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), records=rows)
    held = np.linspace(0., 1., 257, dtype=np.float32)[:, None]
    for n in (128, 1024, 4096):
        points = (np.arange(n, dtype=np.float32)[:, None]+.5)/n
        for i, seed in enumerate(SEEDS):
            rng = np.random.default_rng(seed)
            weights = [w.astype(np.float32) for w in (rng.uniform(-.5, .5, (1, 16)), np.zeros(16),
                                                      rng.uniform(-.5, .5, (16, 1)), np.zeros(1))]
            order = ["torch", "nexde"] if i % 2 == 0 else ["nexde", "torch"]
            results = {name: run(name, target, points, held, weights, seed) for name in order}
            ref = results["torch"][1]
            for route, (times, result) in results.items():
                for a, b in zip(result, ref, strict=True):
                    assert np.isfinite(a).all()
                    np.testing.assert_allclose(a, b, rtol=2e-4, atol=1e-4)
                error = max(float(np.max(np.abs(a-b))) for a, b in zip(result, ref, strict=True))
                rows.append(dict(case="pinn", n=n, route=route, seed=seed, max_difference=error, **times))
            output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
            print(target, n, seed, *(round(results["torch"][0][k]/results["nexde"][0][k], 3)
                                     for k in ("first", "warm")), flush=True)


if __name__ == "__main__":
    benchmark(sys.argv[1], Path(sys.argv[2]))
