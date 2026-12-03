"""Compare a staged Adam and readout fit with the frozen inverse Adam controls."""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
from types import SimpleNamespace
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import compare_nexde as matched  # noqa: E402
from matched_targets import roster  # noqa: E402


CASES = ("inverse-diffusion", "inverse-field")
CANDIDATE = "nexde-readout"
WARMUP, REFINEMENT = 200, 20
DEVELOPMENT_SEED = 97429


class _StagedFit:
    def __init__(self, adam, terms):
        self.adam = adam
        self.terms = terms
        self.readout = None
        self.updates = 0
        self.readout_first_s = self.readout_warm_s = 0.

    def fit(self, steps, rate):
        if self.updates < WARMUP:
            if self.updates + steps > WARMUP:
                raise ValueError("the Adam prefix must end on a training block boundary")
            self.adam.fit(steps, rate)
        else:
            if self.updates != WARMUP or steps != REFINEMENT:
                raise ValueError("the planned readout phase must run in one block")
            from nexde import Trainer

            start = perf_counter()
            self.readout = Trainer(self.adam.model, self.terms, optimizer="readout")
            self.readout.fit(1)
            self.readout_first_s = perf_counter() - start
            start = perf_counter()
            self.readout.fit(steps - 1)
            self.readout_warm_s = perf_counter() - start
        self.updates += steps

    def initial(self):
        if self.readout is None:
            return self.adam.initial()
        return self.readout.loss_and_gradient()

    def prediction(self, points):
        return self.adam.prediction(points)

    def synchronize(self):
        self.adam.synchronize()


def worker():
    if sys.argv[sys.argv.index("--method") + 1] != CANDIDATE:
        return matched.main()
    default_arm, default_emit = matched._arm, matched.emit
    staged = None

    def build(method, case, device, dtype, controls, rates):
        nonlocal staged
        assert method == CANDIDATE
        adam, memory = default_arm("nexde", case, device, dtype, controls, rates)
        staged = _StagedFit(adam, case.terms)
        return staged, memory

    def emit(row):
        assert staged.readout is not None
        warm = row["warm_s"] - staged.readout_first_s
        default_emit({**row, "warm_adam_and_readout_s": warm,
                      "readout_first_s": staged.readout_first_s,
                      "readout_warm_s": staged.readout_warm_s,
                      "readout_accepted_steps": staged.readout._readout.accepted})

    matched._arm, matched.emit = build, emit
    return matched.main()


def versions():
    installed = {}
    for name in ("nexde", "numpy", "jax", "jaxlib", "mlx", "mlx-cuda12", "mlx-cuda13", "pinnx"):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return installed


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "metal", "cuda"))
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    gpu = None
    if args.device == "cuda":
        from uuid import UUID

        selector = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        try:
            if selector != f"GPU-{UUID(selector.removeprefix('GPU-'))}":
                raise ValueError
        except ValueError:
            parser.error("select one GPU by UUID with CUDA_VISIBLE_DEVICES")
        gpu = subprocess.check_output(["nvidia-smi", "--id", selector, "--query-gpu=name,driver_version",
                                      "--format=csv,noheader"], text=True, timeout=10).strip()
    config = json.loads(matched.FROZEN.read_text())
    suite = matched.HERE / "target_suite.json"
    base = json.loads(suite.read_text())
    specs = {case["name"]: case for case in base["cases"]}
    seeds = (DEVELOPMENT_SEED,) if args.development else tuple(config["seeds"])
    matched.emit({
        "kind": "metadata", "scope": "staged readout against frozen Adam controls",
        "device": args.device, "platform": platform.platform(), "gpu": gpu, "cases": CASES, "seeds": seeds,
        "warmup": WARMUP, "refinement": REFINEMENT, "adam_controls_steps": config["steps"],
        "development": args.development, "wheel_sha256": matched.verify_wheel(args.wheel), "versions": versions(),
        "sources_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__), Path(matched.__file__), matched.FROZEN, suite,
                                     matched.HERE / "matched_cases.py", matched.HERE / "target_cases.py",
                                     matched.HERE / "matched_adapters.py", matched.HERE / "pinnx_control.py")},
    })
    matched.__file__ = __file__
    trials = errors = 0
    for i, name in enumerate(CASES):
        controls = roster(base, args.device, specs[name])[2]
        methods = (CANDIDATE, "nexde", *controls)
        for j, seed in enumerate(seeds):
            offset = (i + j) % len(methods)
            order = methods[offset:] + methods[:offset]
            if j % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-readout-") as directory:
                results, directions = {}, {}
                for method in order:
                    gradient = Path(directory) / f"{method}.npy"
                    updates = WARMUP + REFINEMENT if method == CANDIDATE else None
                    trial = SimpleNamespace(device=args.device, dev_steps=updates, timeout=args.timeout)
                    result = matched._trial(trial, method, name, seed, gradient)
                    if result["status"] == "ok":
                        directions[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    trials += 1
                    results[method] = result
                    matched.emit(result)
                for candidate in (CANDIDATE, "nexde"):
                    for control in controls:
                        matched.emit(matched._pair(results[candidate], results[control], directions, specs[name], config))
    matched.emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(errors > 0)


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", PYTORCH_ENABLE_MPS_FALLBACK="0",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      VECLIB_MAXIMUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
