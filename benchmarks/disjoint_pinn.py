"""Replay the CPU PINN control with evaluation sites disjoint from every training set."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import platform
import sys

from autodiff import SEEDS, STEPS, np, nx, solver_trial, torch

ROOT = Path(__file__).resolve().parent


def sites(n):
    train = (np.arange(n)[:, None]+.5)/n
    test = np.linspace(0., 1., 258)[:, None]
    if np.intersect1d(train, test).size:
        raise ValueError("training and validation sites overlap")
    return train, test


def benchmark(path):
    if path.exists():
        raise FileExistsError(path)
    archive = "tensor-014/control.json"
    original = {(r["n"], r["route"], r["seed"]): r for r in json.loads((ROOT/archive).read_text())["records"]
                if r["case"] == "pinn"}
    records = []
    data = dict(python=platform.python_version(), system=platform.platform(), torch=torch.__version__,
                numpy=np.__version__, nexde=nx.__version__, threads=torch.get_num_threads(), steps=STEPS,
                files={name: sha256((ROOT/name).read_bytes()).hexdigest()
                       for name in (archive, "autodiff.py", "disjoint_pinn.py", "disjoint-pinn.md")},
                records=records)
    routes = ["torch", "nexde", "inductor", "nexde-torch"]
    for n in (128, 1024, 4096):
        train, held = sites(n)
        for i, seed in enumerate(SEEDS):
            rng = np.random.default_rng(seed)
            weights = [rng.uniform(-.5, .5, (1, 16)), np.zeros(16), rng.uniform(-.5, .5, (16, 1)), np.zeros(1)]
            trials = {r: solver_trial(r, weights, train, held, seed) for r in routes[i:] + routes[:i]}
            reference = trials["torch"][1]
            for route, (stats, values) in trials.items():
                for value, ref in zip(values, reference, strict=True):
                    np.testing.assert_allclose(value, ref, rtol=2e-7, atol=2e-9, equal_nan=False)
                    if not np.isfinite(value).all():
                        raise ValueError(f"nonfinite {route} result")
                prior = original[n, route, seed]
                for key in ("loss", "warm_loss"):
                    np.testing.assert_allclose(stats[key], prior[key], rtol=2e-7, atol=2e-9)
                error = max(float(np.max(abs(v-r))) for v, r in zip(values, reference, strict=True))
                records.append(dict(n=n, seed=seed, route=route, evaluation_points=len(held),
                                    overlap=int(np.intersect1d(train, held).size), max_difference=error, **stats))
            path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
            print(n, seed, trials["nexde"][0]["rmse"], flush=True)


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
