"""Compare tensor operations with direct PyTorch. See tensor-protocol.md."""
from autodiff import np, nx, torch, tensor_trial, SEEDS, Path, sha256, platform, sys, json, median


def nonlinear(x):
    return ((.2*x).sinh()+x.atan()+(-x.square()).expm1()).square().mean()


def probabilities(x):
    return x.softmax(-1).square().mean()


def repeated(x):
    return ((x.sin()+x.tanh()).square()+(x.sin()+x.tanh())**3).mean()


def main(output, quick=False):
    if output.exists():
        raise FileExistsError(output)
    routes = ["torch", "nexde", "nexde-eager"] + ([] if quick else ["inductor"])
    rows = []
    root = Path(__file__).parent
    metadata = dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
                    nexde=nx.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
                    files={k: sha256((root/k).read_bytes()).hexdigest()
                           for k in ("autodiff.py", "tensor_ops.py", "tensor-protocol.md")}, records=rows)
    for fn in (nonlinear, probabilities, repeated):
        for size in (128, 4096):
            ratios = {r: [] for r in routes}
            for i, seed in enumerate(SEEDS):
                args = (np.random.default_rng(seed).normal(size=(size, 8)),)
                results = {r: tensor_trial(r, fn, args) for r in routes[i:]+routes[:i]}
                times, ref = results["torch"]
                for name, (stats, actual) in results.items():
                    for a, b in zip(actual, ref, strict=True):
                        assert np.isfinite(a).all()
                        np.testing.assert_allclose(a, b, rtol=2e-7, atol=2e-9)
                    error = max(float(np.max(abs(a-b))) for a, b in zip(actual, ref, strict=True))
                    rows.append(dict(case=fn.__name__, n=size, seed=seed, route=name, max_difference=error, **stats))
                    ratios[name].append(times["warm"]/stats["warm"])
                output.write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n")
            print(fn.__name__, size, {k: round(median(v), 3) for k, v in ratios.items()}, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--quick" in sys.argv)
