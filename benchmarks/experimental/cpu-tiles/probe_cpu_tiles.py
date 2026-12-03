"""Compare cache-sized CPU point blocks on the existing matched workloads."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import compare_nexde as benchmark


CASES = ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192")
DEVELOPMENT_SEED = 87349
METHODS = ("nexde", "tile-1024", "tile-2048", "tile-4096", "jax-jvp")


def prepare_tiles(native, block_rows):
    import numpy as np

    from nexde.solver import _PreparedTerm, _TermGroup, _TiledObservation

    def prepare(trainer, terms):
        terms = tuple(terms)
        bulk = terms[0]
        count = len(bulk.points)
        if count <= block_rows:
            return native(trainer, terms)

        def partition(expr, rows):
            if expr.op == "constant" and np.ndim(expr.value):
                if expr.value.shape[0] != count:
                    raise ValueError("expected one forcing value per original row")
                return replace(expr, value=expr.value[rows])
            if expr.op not in ("constant", "field", "add", "sub", "mul", "div"):
                raise ValueError(f"unexpected operation in the frozen pointwise residual: {expr.op}")
            return replace(expr, args=tuple(partition(x, rows) for x in expr.args)) if expr.args else expr

        _, boundary = native(trainer, terms[1:])
        groups, fractions = [], []
        if trainer._dynamic_weights or bulk.sample_weights is not None or bulk.paired or bulk.loss != "mse":
            raise ValueError("this probe uses only the original fixed pointwise MSE terms")
        for start in range(0, count, block_rows):
            rows = slice(start, min(start + block_rows, count))
            fraction = (rows.stop - rows.start) / count
            term = replace(bulk, points=bulk.points[rows], residual=partition(bulk.residual, rows),
                           weight=bulk.weight * fraction)
            prepared = _PreparedTerm(term, trainer.model)
            groups.append(_TermGroup(prepared.plan, (prepared,), trainer.backend))
            fractions.append(fraction)
        return terms, (_TiledObservation(groups, fractions, 0), *boundary)

    return prepare


def work(args, cfg, spec):
    from nexde import Trainer

    if args.method.startswith("tile-"):
        normal_prepare = Trainer._prepare_terms
        normal_arm = benchmark._arm
        Trainer._prepare_terms = prepare_tiles(normal_prepare, int(args.method.split("-")[1]))
        benchmark._arm = lambda _method, *rest: normal_arm("nexde", *rest)
        try:
            benchmark._worker(args, cfg, spec)
        finally:
            Trainer._prepare_terms = normal_prepare
            benchmark._arm = normal_arm
    else:
        benchmark._worker(args, cfg, spec)


def main():
    from importlib.metadata import version

    cfg = json.loads(benchmark.FROZEN.read_text())
    specs = {r["name"]: r for r in json.loads((benchmark.HERE / "target_suite.json").read_text())["cases"]}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", type=Path)
    p.add_argument("--dev-steps", type=int, default=400)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--seed", type=int, default=DEVELOPMENT_SEED)
    p.add_argument("--started", type=float)
    p.add_argument("--gradient", type=Path)
    p.add_argument("--case", choices=CASES)
    args = p.parse_args()
    args.device = "cpu"
    if args.method:
        work(args, cfg, specs[args.case])
        return 0

    import numpy as np

    benchmark.emit(dict(kind="metadata", platform=platform.platform(), cpu_threads=1, cases=CASES,
                        seed=args.seed, methods=METHODS, development_steps=args.dev_steps,
                        versions={"numpy": version("numpy"), "jax": version("jax")},
                        wheel_sha256=benchmark.verify_wheel(args.wheel)))
    with TemporaryDirectory(prefix="nexde-cpu-tiles-") as directory:
        for index, name in enumerate((args.case,) if args.case else CASES):
            trials, gradients = {}, {}
            order = METHODS[index:] + METHODS[:index]
            for method in order:
                file = Path(directory)/(method + ".npy")
                start = perf_counter()
                completed = subprocess.run(
                    [sys.executable, __file__, "--case", name, "--method", method, "--seed", str(args.seed),
                     "--started", repr(start), "--gradient", str(file), "--dev-steps", str(args.dev_steps)],
                    check=True, text=True, capture_output=True, timeout=180, env=os.environ,
                )
                row = dict(kind="result", case=name, method=method, seed=args.seed, device="cpu",
                           process_wall_s=perf_counter()-start, **json.loads(completed.stdout))
                trials[method] = row
                gradients[method] = np.load(file, allow_pickle=False)
                benchmark.emit(row)
            for name_a in (m for m in METHODS if m.startswith("tile-")):
                for name_b in ("nexde", "jax-jvp"):
                    benchmark.emit(benchmark._pair(trials[name_a], trials[name_b], gradients, specs[name], cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
