"""Time numerically ordered CUDA activation kernels against the current wheel."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
sys.path[:0] = [str(BENCHMARKS), str(BENCHMARKS / "experimental/cuda-affine-mse")]

import compare_nexde as matched
from compare_representative_schedules import Run
from cuda_check import _check_files, _model_hashes
from cuda_stencils import cuda_activation
from replay_wheels import _configure_independent_controls

CASES = ("poisson2d-8192", "heat1d-4096", "clamped-beam", "inverse-diffusion")
SEEDS = (108043, 108067)
METHODS = ("public-eager", "ordered-eager", "jax-jet-ad-cuda")


def worker():
    import matched_adapters
    import nexde.solver as solver

    installed = os.environ["NEXDE_ORDERED_MODE"] == "installed"
    ptx = None if installed else Path(os.environ["NEXDE_ORDERED_PTX"])
    _configure_independent_controls()
    matched_adapters.ArrayAD.completed_updates = property(lambda arm: arm.iteration)
    default_arm, default_emit = matched._arm, matched.emit
    observed = {}

    def arm(method, case, device, dtype, controls, rates):
        if method not in METHODS[:2]:
            return default_arm(method, case, device, dtype, controls, rates)
        trainer = matched_adapters.Trainer
        loader = getattr(solver, "eager_cuda_activation", None)

        def configure(*args, **kwargs):
            return trainer(*args, **{**kwargs, "compile": False})

        matched_adapters.Trainer = configure
        if installed and method == "public-eager":
            solver.eager_cuda_activation = lambda *_: None
        try:
            fit, peak = default_arm("nexde", case, device, dtype, controls, rates)
        finally:
            matched_adapters.Trainer = trainer
            if installed:
                solver.eager_cuda_activation = loader
        if fit.trainer.compiled:
            raise RuntimeError("the requested public eager route was compiled")
        if installed:
            count = sum(group.accelerator is not None for group in fit.trainer.groups
                        if isinstance(group, solver._TermGroup))
            if bool(count) != (method == "ordered-eager"):
                raise RuntimeError("unexpected packaged CUDA stencil selection")
        else:
            count = 0
        if not installed and method == "ordered-eager":
            for group in fit.trainer.groups:
                if type(group) is not solver._TermGroup or len(group.plan.keys) < 2:
                    continue
                handle = cuda_activation(fit.backend.xp, group.plan, ptx)
                if handle is not None:
                    group.accelerator = handle
                    count += 1
            if not count:
                raise RuntimeError("fit did not exercise an ordered CUDA stencil")
        observed.update(fit=fit, stencils=count)
        return fit, peak

    def emit(row):
        if observed:
            row = {**row, "state_sha256": _model_hashes(observed["fit"]), "ordered_stencils": observed["stencils"]}
        default_emit(row)

    matched._arm, matched.emit = arm, emit
    return matched.main()


def run(args):
    cfg = json.loads(matched.FROZEN.read_text())
    suite = BENCHMARKS / "target_suite.json"
    specs = {row["name"]: row for row in json.loads(suite.read_text())["cases"]}
    gpu = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                   "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                  text=True, timeout=10).strip()
    sources = (Path(__file__), Path(matched.__file__), suite, matched.FROZEN,
               HERE / "cuda_stencils.py", HERE / "strict_activation.py", HERE / "cuda_check.py",
               BENCHMARKS / "matched_adapters.py", BENCHMARKS / "experimental/cuda-affine-mse/replay_wheels.py")
    seeds = tuple(cfg["seeds"]) if args.frozen_seeds else SEEDS
    ptx = files("nexde").joinpath("data", "cuda_jets") if args.installed else args.ptx.resolve()
    mode = "installed" if args.installed else "prototype"
    matched.emit({"kind":"metadata", "cases":CASES, "seeds":seeds, "methods":METHODS, "device":"cuda",
                  "mode":mode, "wheel":args.wheel.name,
                  "gpu":gpu, "steps":cfg["steps"], "wheel_sha256":matched.verify_wheel(args.wheel),
                  "stencil_compilation_sha256":_check_files(ptx, args.compile_report),
                  "versions":matched._versions(("nexde","numpy","mlx","jax","jaxlib")),
                  "sources_sha256":{p.name: sha256(p.read_bytes()).hexdigest() for p in sources}})
    matched.__file__ = __file__
    os.environ["NEXDE_ORDERED_MODE"] = mode
    if not args.installed:
        os.environ["NEXDE_ORDERED_PTX"] = str(ptx)
    run = Run("cuda", args.wheel, 120.)
    trials = errors = 0
    for i, case in enumerate(CASES):
        for j, seed in enumerate(seeds):
            offset = (i+j) % len(METHODS)
            order = METHODS[offset:] + METHODS[:offset]
            samples, gradients = {}, {}
            with TemporaryDirectory(prefix="ordered-jets-trials-") as base:
                for method in reversed(order) if j % 2 else order:
                    with TemporaryDirectory(dir=base, prefix="empty-ptx-") as cache:
                        os.environ["MLX_PTX_CACHE_DIR"] = cache
                        gradient = Path(base) / f"{method}.npy"
                        row = matched._trial(run, method, case, seed, gradient)
                    samples[method] = row
                    trials += 1
                    if row["status"] == "ok":
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    matched.emit(row)
                for control in ("public-eager", "jax-jet-ad-cuda"):
                    left, right = samples["ordered-eager"], samples[control]
                    pair = matched._pair(left, right, gradients, specs[case], cfg)
                    if control == "public-eager" and left["status"] == right["status"] == "ok":
                        pair["exact_state_and_validation"] = (left["state_sha256"] == right["state_sha256"]
                                                               and left["validation"] == right["validation"]
                                                               and left["final_loss"] == right["final_loss"])
                    matched.emit(pair)
    matched.emit({"kind":"complete","trials":trials,"errors":errors})
    return bool(errors)


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ptx", type=Path)
    source.add_argument("--installed", action="store_true")
    parser.add_argument("--frozen-seeds", action="store_true")
    parser.add_argument("--compile-report", type=Path, required=True)
    args = parser.parse_args()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu or "," in gpu:
        parser.error("select one physical CUDA device")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", MLX_USE_CUDA_GRAPHS="0",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONDONTWRITEBYTECODE="1")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
