"""Screen CUDA compilation granularity at matched work and accuracy."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import compare_nexde as matched


SEEDS = (106349, 106361)
ARMS = ("stock", "native-eager", "adam-only", "direct-launch")
INVERSE = {"inverse-diffusion", "inverse-field"}
GATES = {"max_target_ratio": .965, "max_total_ratio": 1., "max_warm_ratio": 1.10,
         "require_all_accuracy_pairs": True}


def use_eager_update(trainer, compile_steps):
    backend = trainer.backend
    backend.compile = lambda function, enabled: function
    try:
        compile_steps(trainer)
    finally:
        del backend.compile


def use_split_update(trainer):
    xp = trainer.backend.xp
    beta1, beta2 = trainer.betas
    epsilon = trainer.epsilon

    def update(parameters, old_m, old_v, corrections, grad):
        m = tuple(beta1 * prev + (1 - beta1) * g for prev, g in zip(old_m, grad))
        v = tuple(beta2 * prev + (1 - beta2) * (g * g) for prev, g in zip(old_v, grad))
        parameters = tuple(p - corrections[0] * a / (xp.sqrt(b) / corrections[1] + epsilon)
                           for p, a, b in zip(parameters, m, v))
        return parameters, m, v

    apply_update = trainer.backend.compile(update, True)

    def train(parameters, old_m, old_v, corrections, weights=None):
        loss, grad = trainer._loss_and_gradient(parameters, weights)
        new, m, v = apply_update(parameters, old_m, old_v, corrections, grad)
        return new, m, v, loss

    trainer._training_step = train


def worker():
    method_index = sys.argv.index("--method") + 1
    arm = sys.argv[method_index]
    case = sys.argv[sys.argv.index("--case") + 1]
    os.environ.pop("MLX_USE_CUDA_GRAPHS", None)
    if arm == "direct-launch":
        os.environ["MLX_USE_CUDA_GRAPHS"] = "0"

    from nexde import Trainer

    compile_steps = Trainer._compile_steps
    changed = 0

    def configure(trainer):
        nonlocal changed
        if trainer.optimizer != "adam" or trainer.backend.gpu_kernel != "cuda" or not trainer.compiled:
            return compile_steps(trainer)
        changed += 1
        if arm == "native-eager":
            return use_eager_update(trainer, compile_steps)
        compile_steps(trainer)
        if arm == "adam-only":
            use_split_update(trainer)
        return None

    Trainer._compile_steps = configure
    default_emit = matched.emit

    def emit(row):
        if changed != 1:
            raise RuntimeError("expected one native CUDA Adam optimizer")
        default_emit({**row, "compile_strategy": arm})

    matched.emit = emit
    try:
        if case in INVERSE:
            sys.argv[method_index] = "nexde-readout"
            directory = matched.HERE / "experimental" / "joint-readout"
            sys.path.insert(0, str(directory))
            return runpy.run_path(str(directory / "compare.py"))["worker"]()
        sys.argv[method_index] = "nexde"
        return matched.main()
    finally:
        Trainer._compile_steps = compile_steps


def replay(args):
    import numpy as np

    manifest = matched.HERE / "target_suite.json"
    cases = {item["name"]: item for item in json.loads(manifest.read_text())["cases"]}
    plan = json.loads(matched.FROZEN.read_text())
    source = Path(__file__).resolve()
    paths = (source, manifest, matched.FROZEN, Path(matched.__file__),
             matched.HERE / "experimental" / "joint-readout" / "compare.py",
             matched.HERE / "experimental" / "gpu-readout" / "replay.py",
             matched.HERE / "target_cases.py", matched.HERE / "matched_adapters.py")
    physical = runpy.run_path(str(paths[5]))["physical_gpu"]()
    matched.emit({"kind": "metadata", "scope": "development", "gpu": physical,
                  "versions": {name: version(name) for name in ("nexde", "mlx", "numpy")},
                  "wheel_sha256": matched.verify_wheel(args.wheel), "arms": ARMS, "seeds": SEEDS,
                  "cases": tuple(cases), "inverse_cases": sorted(INVERSE), "gates": GATES,
                  "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}})
    matched.__file__ = __file__
    total = errors = 0
    pairs = {arm: [] for arm in ARMS[1:]}
    for i, (name, spec) in enumerate(cases.items()):
        for j, seed in enumerate(SEEDS):
            pivot = (i + j) % len(ARMS)
            order = ARMS[pivot:] + ARMS[:pivot]
            if j:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-cuda-compiler-") as temp:
                rows, gradients = {}, {}
                for arm in order:
                    g = Path(temp) / f"{arm}.npy"
                    run = SimpleNamespace(device="cuda", dev_steps=220 if name in INVERSE else None,
                                          timeout=args.timeout)
                    row = matched._trial(run, arm, name, seed, g)
                    matched.emit(row)
                    rows[arm] = row
                    total += 1
                    if row["status"] == "ok":
                        gradients[arm] = np.load(g, allow_pickle=False)
                    else:
                        errors += 1
                for arm in ARMS[1:]:
                    pair = matched._pair(rows[arm], rows["stock"], gradients, spec, plan)
                    pairs[arm].append(pair)
                    matched.emit(pair)
    summaries = {}
    for arm, rows in pairs.items():
        qualified = [row for row in rows if row["qualified"] and row["target_qualified"]]
        values = {metric: median(item[metric] for item in qualified) if qualified else None
                  for metric in ("target_ratio", "total_ratio", "warm_ratio")}
        passed = bool(len(qualified) == len(rows) and values["target_ratio"] <= GATES["max_target_ratio"]
                      and values["total_ratio"] <= GATES["max_total_ratio"]
                      and values["warm_ratio"] <= GATES["max_warm_ratio"])
        summaries[arm] = {"pairs": len(rows), "qualified": len(qualified), "passed": passed, **values}
    matched.emit({"kind": "complete", "trials": total, "errors": errors, "arms": summaries})
    return int(errors > 0)


def main():
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=90.)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
