"""Compare installed CUDA XLA wheels after the same observed Adam updates."""

import argparse
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_cuda_xla
import compare_nexde as matched
import compact_probe


BEFORE, AFTER, CAPTURE = "xla-stock", "xla-counted", "xla-counted-capture"
JAX, UNTUNED = "jax-jet-ad-cuda", "jax-jet-ad-cuda-no-autotune"
CANDIDATES = (AFTER, CAPTURE)
CONTROLS = (JAX, UNTUNED, "pinnx", "mlx-ad", "mlx-jet-ad")
METHODS = (BEFORE, *CANDIDATES, *CONTROLS)
SCREEN = (
    ("poisson1d", 108409), ("heat1d-4096", 108409), ("poisson2d-8192", 108409),
    ("inverse-diffusion", 80329), ("clamped-beam", 108409), ("caputo", 108409),
    ("condition-bundle", 108409), ("index1-dae", 108409),
)


def worker():
    slot = sys.argv.index("--method") + 1
    method = sys.argv[slot]
    if method in (JAX, UNTUNED):
        if method == UNTUNED:
            import jax

            original_jit = jax.jit

            @wraps(original_jit)
            def jit(*args, **kwargs):
                options = kwargs.pop("compiler_options", None)
                return original_jit(*args, compiler_options={**(options or {}), "xla_gpu_autotune_level": 0}, **kwargs)

            jax.jit = jit
        sys.argv[slot] = JAX
        return compact_probe.worker()
    if method == CAPTURE:
        from nexde.backend import Backend

        original_compile = Backend.compile

        def compile_block(backend, function, enabled):
            if enabled and backend.device.startswith("cuda-xla") and function.__name__ == "block":
                options = {"xla_gpu_enable_command_buffer": compact_probe.COMMANDS}
                return backend.jax.jit(function, compiler_options=options)
            return original_compile(backend, function, enabled)

        Backend.compile = compile_block
    if method in (BEFORE, *CANDIDATES):
        sys.argv[slot] = "nexde-cuda-xla"
        return compare_cuda_xla._worker()
    return matched.main()


def run(args):
    config = json.loads(matched.FROZEN.read_text())
    suite = matched.HERE / "target_suite.json"
    specs = {case["name"]: case for case in json.loads(suite.read_text())["cases"]}
    plan = tuple((case, seed) for case in specs for seed in config["seeds"]) if args.representative else SCREEN
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version,compute_cap",
         "--format=csv,noheader"], text=True, timeout=10,
    ).strip()
    files = (Path(__file__), matched.FROZEN, suite, Path(matched.__file__),
             Path(compare_cuda_xla.__file__), Path(compact_probe.__file__),
             matched.HERE / "target_cases.py", matched.HERE / "matched_adapters.py", matched.HERE / "pinnx_control.py")
    matched.emit(dict(
        kind="metadata", plan=plan, steps=config["steps"], methods=METHODS, gpu=gpu,
        reference=args.reference_wheel.name, reference_sha256=sha256(args.reference_wheel.read_bytes()).hexdigest(),
        wheel=args.wheel.name, wheel_sha256=matched.verify_wheel(args.wheel),
        versions=matched._versions(("nexde", "numpy", "jax", "jaxlib", "pinnx", "mlx")),
        inputs_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
        compiler_options={CAPTURE: {"xla_gpu_enable_command_buffer": compact_probe.COMMANDS},
                          UNTUNED: {"xla_gpu_autotune_level": 0}},
        require_observed_updates=True,
    ))
    matched.__file__ = __file__
    args.device, args.dev_steps = "cuda", None
    trials = errors = 0
    with TemporaryDirectory(prefix="nexde-counted-loop-") as scratch:
        for i, (case, seed) in enumerate(plan):
            offset = i % len(METHODS)
            order = METHODS[offset:] + METHODS[:offset]
            rows, gradients = {}, {}
            for method in reversed(order) if i % 2 else order:
                path = Path(scratch) / (method + ".npy")
                python = args.reference_python if method == BEFORE else None
                row = matched._trial(args, method, case, seed, path, python=python)
                if row["status"] == "ok" and row.get("observed_updates") != config["steps"]:
                    raise RuntimeError(f"{method} reported a different optimizer budget")
                if row["status"] == "ok":
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
                rows[method] = row
                matched.emit(row)
                trials += 1
            for method in (BEFORE, *CANDIDATES):
                references = CONTROLS if method == BEFORE else (BEFORE, *CONTROLS)
                for ref in references:
                    matched.emit(matched._pair(rows[method], rows[ref], gradients, specs[case], config,
                                               require_observed=True))
    matched.emit(dict(kind="complete", trials=trials, errors=errors))
    return int(bool(errors))


def main():
    if "--worker" in sys.argv:
        with TemporaryDirectory(prefix="nexde-counted-loop-ptx-") as cache:
            os.environ["MLX_PTX_CACHE_DIR"] = cache
            return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--reference-python", required=True, type=Path)
    parser.add_argument("--reference-wheel", required=True, type=Path)
    parser.add_argument("--representative", action="store_true")
    parser.add_argument("--timeout", type=float, default=160.)
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible or args.timeout <= 0:
        parser.error("select one physical NVIDIA GPU by UUID and a positive timeout")
    local_options = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                         JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1",
                         XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0", MLX_ENABLE_TF32="0")
    os.environ.update(local_options)
    check_reference = (
        "import sys; from pathlib import Path; from compare_nexde import verify_wheel; "
        "verify_wheel(Path(sys.argv[1]))"
    )
    subprocess.run([args.reference_python, "-c", check_reference, args.reference_wheel],
                   check=True, timeout=30)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
