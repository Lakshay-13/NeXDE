"""Test whether a shorter quasi-Newton prefix preserves joint inverse refinement."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys

from compare_representative_schedules import GPU_DRIVER, READOUT, Run, adam as matched
from cuda_optimizers_screen import QuasiNewtonFit, STAGED_INVERSE


SEEDS = (106637, 106649, 106657)
CANDIDATE = "nexde-lbfgs-readout"
INCUMBENT = "nexde-readout-direct"
PREFIX, REFINEMENT = 100, 20
AD_LBFGS_STEPS = 150
MLX_LBFGS = {"mlx-ad-lbfgs-direct": "mlx-ad", "mlx-jet-ad-lbfgs-direct": "mlx-jet-ad"}
CONTROLS = ("mlx-ad", "mlx-jet-ad", "mlx-ad-direct", "mlx-jet-ad-direct", "pinnx", *MLX_LBFGS)
INTERNAL_TARGET_RATIO = .90


class RefinedFit(QuasiNewtonFit):
    def fit(self, steps, rate):
        if self.updates == PREFIX:
            from nexde import Trainer

            if steps != REFINEMENT:
                raise ValueError("the joint readout phase must use the planned update budget")
            self.trainer = Trainer(self.model, self.terms, optimizer="readout")
        super().fit(steps, rate)


def worker():
    from matched_adapters import ArrayAD
    from nexde._lbfgs import LBFGS

    class LBFGSControl(ArrayAD):
        def __init__(self, case, dtype, method):
            super().__init__(case, "cuda", method, dtype)
            self.lbfgs = LBFGS(self.backend, self._vg, self.params, 10)

        def fit(self, steps, rate):
            evaluation = None
            with self.backend.scope():
                for _ in range(steps):
                    self.params, _, evaluation = self.lbfgs.advance(self.params, 1., evaluation)
                self.backend.evaluate(self.params)

    method_index = sys.argv.index("--method") + 1
    method = sys.argv[method_index]
    os.environ.pop("MLX_USE_CUDA_GRAPHS", None)
    if method == CANDIDATE or method.endswith("-direct"):
        os.environ["MLX_USE_CUDA_GRAPHS"] = "0"
    if method == INCUMBENT:
        sys.argv[method_index] = "nexde-readout"
        return runpy.run_path(str(READOUT / "compare.py"))["worker"]()
    if method == CANDIDATE or method in MLX_LBFGS:
        def build(method, case, device, dtype, controls, rates):
            import mlx.core as mx

            mx.reset_peak_memory()
            if method == CANDIDATE:
                fit = RefinedFit(case, dtype, 0)
            else:
                fit = LBFGSControl(case, dtype, MLX_LBFGS[method])
            return fit, mx.get_peak_memory

        matched._arm = build
    else:
        sys.argv[method_index] = method.removesuffix("-direct")
    return matched.main()


def main():
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      TORCHINDUCTOR_FORCE_DISABLE_CACHES="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    config = json.loads(matched.FROZEN.read_text())
    config["seeds"] = SEEDS
    manifest = json.loads((matched.HERE / "target_suite.json").read_text())
    specs = {case["name"]: case for case in manifest["cases"] if case["name"] in STAGED_INVERSE}
    manifest["cases"] = list(specs.values())
    source = Path(__file__).resolve()
    paths = (source, source.with_name("cuda_optimizers_screen.py"), GPU_DRIVER, READOUT / "compare.py")
    gpu = runpy.run_path(str(GPU_DRIVER))["physical_gpu"]()
    real_trial, real_emit = matched._trial, matched.emit

    def run_trial(run, method, name, seed, gradient):
        steps = {CANDIDATE: PREFIX + REFINEMENT, INCUMBENT: 220,
                 **dict.fromkeys(MLX_LBFGS, AD_LBFGS_STEPS)}
        return real_trial(replace(run, dev_steps=steps.get(method)), method, name, seed, gradient)

    def emit(row):
        if row["kind"] == "metadata":
            row["frozen_run"] = False
            row["device_observed"] = gpu
            row["development_schedule"] = {"candidate": (PREFIX, REFINEMENT), "control_lbfgs": AD_LBFGS_STEPS,
                                           "require_all_final_and_target_pairs_vs_incumbent": True,
                                           "maximum_median_target_ratio_vs_incumbent": INTERNAL_TARGET_RATIO}
            row["inputs_sha256"].update({path.name: sha256(path.read_bytes()).hexdigest() for path in paths})
        real_emit(row)

    matched._trial, matched.emit = run_trial, emit
    matched.roster = lambda manifest, device, spec: (CANDIDATE, (), (INCUMBENT, *CONTROLS), "mlx-ad")
    matched.__file__ = str(source)
    return matched._run(Run("cuda", args.wheel, args.timeout), config, manifest, specs)


if __name__ == "__main__":
    raise SystemExit(main())
