"""Screen native CUDA L-BFGS schedules with the representative held-out checks."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import compare_nexde as matched


SEEDS = (106573, 106591, 106619)
STAGED_INVERSE = ("inverse-diffusion", "inverse-field")
SCHEDULES = {"adam-reference": None, "lbfgs": 0, "adam-lbfgs": 50}
LBFGS_BUDGET = 150
MAX_TARGET_RATIO = .94


class QuasiNewtonFit:
    def __init__(self, case, dtype, adam_prefix):
        from nexde import MLP, Trainer

        self.model = MLP(case.widths, device="cuda-mlx", dtype=dtype, parameters=case.weights,
                         coefficients=case.coefficients, hard_constraints=case.hard_constraints)
        self.terms = case.terms
        self.adam_prefix = adam_prefix
        self.updates = 0
        self.trainer = Trainer(self.model, self.terms, optimizer="adam" if adam_prefix else "lbfgs")
        if self.model.backend.gpu_kernel != "cuda" or not self.trainer.compiled:
            raise RuntimeError("the screen needs compiled native CUDA differentiation")

    def initial(self):
        return self.trainer.loss_and_gradient()

    def fit(self, steps, rate):
        if self.adam_prefix and self.updates == self.adam_prefix:
            from nexde import Trainer

            self.trainer = Trainer(self.model, self.terms, optimizer="lbfgs")
        if self.updates < self.adam_prefix:
            if self.updates + steps > self.adam_prefix:
                raise ValueError("the Adam prefix must end at a training block boundary")
            self.trainer.lr = rate
        self.trainer.fit(steps, record_every=steps)
        self.updates += steps

    def prediction(self, points):
        return self.model.predict(points), self.model.coefficients

    def synchronize(self):
        self.model.backend.synchronize()


def worker():
    os.environ["MLX_USE_CUDA_GRAPHS"] = "0"
    method_index = sys.argv.index("--method") + 1
    method = sys.argv[method_index]
    case = sys.argv[sys.argv.index("--case") + 1]
    if method == "adam-reference":
        if case in STAGED_INVERSE:
            sys.argv[method_index] = "nexde-readout"
            path = matched.HERE / "experimental/joint-readout/compare.py"
            return runpy.run_path(str(path))["worker"]()
        sys.argv[method_index] = "nexde"
        return matched.main()

    def build(method, case, device, dtype, controls, rates):
        import mlx.core as mx

        mx.reset_peak_memory()
        return QuasiNewtonFit(case, dtype, SCHEDULES[method]), mx.get_peak_memory

    matched._arm = build
    return matched.main()


def replay(args):
    import numpy as np

    manifest = matched.HERE / "target_suite.json"
    plan = json.loads(matched.FROZEN.read_text())
    cases = {case["name"]: case for case in json.loads(manifest.read_text())["cases"]}
    source = Path(__file__).resolve()
    gpu_driver = matched.HERE / "experimental/gpu-readout/replay.py"
    paths = (source, manifest, matched.FROZEN, Path(matched.__file__), gpu_driver,
             matched.HERE / "experimental/joint-readout/compare.py",
             matched.HERE / "target_cases.py", matched.HERE / "matched_adapters.py")
    methods = tuple(SCHEDULES)
    matched.emit({"kind": "metadata", "scope": "development", "device": "cuda",
                  "gpu": runpy.run_path(str(gpu_driver))["physical_gpu"](),
                  "wheel_sha256": matched.verify_wheel(args.wheel), "cases": tuple(cases),
                  "seeds": SEEDS, "adam_prefixes": SCHEDULES, "steps_new": LBFGS_BUDGET,
                  "learning_rate_lbfgs": 1., "validation_every": plan["validation_every"],
                  "staged_inverse": STAGED_INVERSE, "maximum_median_target_ratio": MAX_TARGET_RATIO,
                  "require_all_final_and_target_pairs": True,
                  "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}})
    matched.__file__ = str(source)
    errors = 0
    pairs = {name: [] for name in methods[1:]}
    for i, (name, spec) in enumerate(cases.items()):
        for j, seed in enumerate(SEEDS):
            pivot = (i + j) % len(methods)
            order = methods[pivot:] + methods[:pivot]
            if (i + j) % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-cuda-lbfgs-") as directory:
                results, directions = {}, {}
                for method in order:
                    grad = Path(directory) / f"{method}.npy"
                    limit = (220 if name in STAGED_INVERSE else None) if method == methods[0] else LBFGS_BUDGET
                    run = SimpleNamespace(device="cuda", dev_steps=limit, timeout=args.timeout)
                    results[method] = row = matched._trial(run, method, name, seed, grad)
                    matched.emit(row)
                    if row["status"] == "ok":
                        directions[method] = np.load(grad, allow_pickle=False)
                    else:
                        errors += 1
                for method in methods[1:]:
                    row = matched._pair(results[method], results[methods[0]], directions, spec, plan)
                    pairs[method].append(row)
                    matched.emit(row)

    outcomes = {}
    for method, rows in pairs.items():
        targets = [row["target_ratio"] for row in rows if row["target_qualified"]]
        target = median(targets) if targets else None
        qualified = sum(row["qualified"] for row in rows)
        outcomes[method] = {"final_pairs": qualified, "target_pairs": len(targets), "pairs": len(rows),
                            "median_target_ratio": target,
                            "passed": qualified == len(targets) == len(rows) and target <= MAX_TARGET_RATIO}
    matched.emit({"kind": "complete", "trials": len(cases)*len(SEEDS)*len(methods), "errors": errors,
                  "outcomes": outcomes})
    return int(errors > 0)


def main():
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      PYTORCH_ENABLE_MPS_FALLBACK="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=60.)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
