"""Test native fusion and fixed-bound CPU-XLA Adam at equal work."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import compare_nexde as bench  # noqa: E402


CASES = ("poisson1d", "inverse-diffusion", "caputo", "condition-bundle", "spherical-shell",
         "inverse-field", "index1-dae")
SEED = 146131
CANDIDATES = ("nexde", "native-fused", "nexde-xla", "xla-static", "xla-unroll-two")
CONTROLS = ("jax-jvp", "jax-jet-ad")
METHODS = (*CANDIDATES, *CONTROLS)


def lower_native_kernel_threshold():
    from nexde import jets

    for function in (jets.forward, jets._scalar_readout_pullback):
        code = function.__code__
        if 65536 not in code.co_consts:
            raise RuntimeError("the installed native fusion threshold changed")
        function.__code__ = code.replace(co_consts=tuple(8192 if k == 65536 else k for k in code.co_consts))


def use_full_cpu_blocks(unroll):
    from nexde import Trainer
    from nexde import solver

    original = Trainer._compile_steps

    def compile_steps(trainer):
        if trainer.backend.device != "cpu-xla" or trainer.optimizer != "adam" or not trainer.compiled:
            return original(trainer)
        flag, old_limit = trainer._cuda_xla_adam, solver._CUDA_XLA_STATIC_JET_ROWS
        trainer._cuda_xla_adam = True
        solver._CUDA_XLA_STATIC_JET_ROWS = 1 << 20
        try:
            return original(trainer)
        finally:
            trainer._cuda_xla_adam, solver._CUDA_XLA_STATIC_JET_ROWS = flag, old_limit

    Trainer._compile_steps = compile_steps
    if unroll:
        from jax import lax

        original_loop = lax.fori_loop

        def fori_loop(lower, upper, body, initial, *, unroll=None):
            if getattr(body, "__name__", "") == "step_full":
                unroll = 2
            return original_loop(lower, upper, body, initial, unroll=unroll)

        lax.fori_loop = fori_loop


def worker():
    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    if method == "native-fused":
        lower_native_kernel_threshold()
        sys.argv[index] = "nexde"
    elif method in ("xla-static", "xla-unroll-two"):
        use_full_cpu_blocks(unroll=method == "xla-unroll-two")
        sys.argv[index] = "nexde-xla"
    return bench.main()


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("the plan requires Apple silicon")
    args.device, args.dev_steps, args.timeout = "cpu", None, 115.
    os.environ.update(JAX_ENABLE_COMPILATION_CACHE="false", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    frozen = json.loads(bench.FROZEN.read_text())
    suite = bench.HERE / "target_suite.json"
    specs = {case["name"]: case for case in json.loads(suite.read_text())["cases"]}
    files = (Path(__file__), HERE / "PLAN.md", Path(bench.__file__), bench.FROZEN, suite,
             bench.HERE / "matched_adapters.py", bench.HERE / "matched_cases.py", bench.HERE / "target_cases.py")
    bench.emit({"kind": "metadata", "platform": platform.platform(), "device": "cpu", "seeds": [SEED],
                "cases": CASES, "methods": METHODS, "steps": frozen["steps"], "require_observed_updates": True,
                "wheel": args.wheel.name, "wheel_sha256": bench.verify_wheel(args.wheel),
                "blas": np.__config__.CONFIG["Build Dependencies"]["blas"]["name"],
                "versions": bench._versions(("nexde", "numpy", "jax", "jaxlib")),
                "inputs_sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in files}})
    bench.__file__ = __file__
    errors = 0
    with TemporaryDirectory(prefix="nexde-apple-warm-") as scratch:
        for i, case in enumerate(CASES):
            rows, gradients = {}, {}
            order = METHODS[i:] + METHODS[:i]
            for method in (order if i % 2 == 0 else order[::-1]):
                path = Path(scratch) / (method + ".npy")
                row = bench._trial(args, method, case, SEED, path)
                rows[method] = row
                bench.emit(row)
                if row["status"] == "ok":
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
            for candidate in CANDIDATES:
                for comparison in CONTROLS:
                    bench.emit(bench._pair(rows[candidate], rows[comparison], gradients, specs[case], frozen,
                                           require_observed=True))
    bench.emit({"kind": "complete", "trials": len(CASES) * len(METHODS), "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
