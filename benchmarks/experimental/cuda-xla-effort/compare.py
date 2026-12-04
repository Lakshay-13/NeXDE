"""Compare CUDA compilation policies at fixed observed Adam updates."""

import argparse
from functools import partial, wraps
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


UNTUNED = {"xla_gpu_autotune_level": 0}
POLICIES = {
    "default": ("UNKNOWN", {}, False),
    "untuned": ("UNKNOWN", UNTUNED, False),
    "o1": ("O1", UNTUNED, False),
    "o0": ("O0", UNTUNED, False),
    "o1-capture": ("O1", UNTUNED, True),
    "ptx-o0": ("UNKNOWN", {**UNTUNED, "xla_gpu_disable_gpuasm_optimizations": True}, False),
}
CANDIDATES = tuple(f"xla-{policy}" for policy in POLICIES)
CONTROLS = tuple(f"jax-{policy}" for policy in POLICIES)
METHODS = (*CANDIDATES, *CONTROLS)
CASES = (("poisson1d", 108587), ("poisson2d-8192", 108587), ("heat1d-4096", 108587),
         ("inverse-diffusion", 80329), ("clamped-beam", 108587), ("caputo", 108587))


def worker():
    slot = sys.argv.index("--method") + 1
    method, _, policy = sys.argv[slot].partition("-")
    level, options, capture = POLICIES[policy]
    os.environ["JAX_OPTIMIZATION_LEVEL"] = level
    if options or capture:
        import jax

        original = jax.jit

        @wraps(original)
        def jit(function=None, *args, **kwargs):
            if function is None:
                return partial(jit, *args, **kwargs)
            flags = {**(kwargs.pop("compiler_options", None) or {}), **options}
            loop = "block" if method == "xla" else "repeat"
            if capture and getattr(function, "__name__", None) == loop:
                flags["xla_gpu_enable_command_buffer"] = compact_probe.COMMANDS
            return original(function, *args, compiler_options=flags, **kwargs)

        jax.jit = jit
    if method == "xla":
        sys.argv[slot] = "nexde-cuda-xla"
        return compare_cuda_xla._worker()
    sys.argv[slot] = compact_probe.JAX
    return compact_probe.worker()


def run(args):
    config = json.loads(matched.FROZEN.read_text())
    suite = matched.HERE / "target_suite.json"
    cases = {case["name"]: case for case in json.loads(suite.read_text())["cases"]}
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version,compute_cap",
         "--format=csv,noheader"], text=True, timeout=10,
    ).strip()
    sources = (Path(__file__), Path(matched.__file__), Path(compare_cuda_xla.__file__), Path(compact_probe.__file__),
               matched.FROZEN, suite, matched.HERE / "matched_adapters.py", matched.HERE / "target_cases.py")
    matched.emit(dict(
        kind="metadata", plan=CASES, methods=METHODS, steps=config["steps"], gpu=gpu, policies=POLICIES,
        command_buffers=compact_probe.COMMANDS, require_observed_updates=True,
        wheel=args.wheel.name, wheel_sha256=matched.verify_wheel(args.wheel),
        versions=matched._versions(("nexde", "jax", "jaxlib", "numpy")),
        inputs_sha256={file.name: sha256(file.read_bytes()).hexdigest() for file in sources},
    ))
    matched.__file__ = __file__
    args.device, args.dev_steps = "cuda", None
    errors = trials = 0
    with TemporaryDirectory(prefix="nexde-xla-effort-") as scratch:
        for i, (case, seed) in enumerate(CASES):
            order = METHODS[i:] + METHODS[:i]
            rows, gradients = {}, {}
            for method in reversed(order) if i % 2 else order:
                path = Path(scratch, f"{method}.npy")
                row = matched._trial(args, method, case, seed, path)
                if row["status"] == "ok":
                    if row.get("observed_updates") != config["steps"]:
                        raise RuntimeError(f"{method} reported a different optimizer budget")
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
                rows[method] = row
                matched.emit(row)
                trials += 1
            for candidate in CANDIDATES:
                for reference in CONTROLS:
                    matched.emit(matched._pair(rows[candidate], rows[reference], gradients, cases[case], config,
                                               require_observed=True))
    matched.emit(dict(kind="complete", trials=trials, errors=errors))
    return int(bool(errors))


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=100.)
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible or args.timeout <= 0:
        parser.error("select one physical NVIDIA GPU by UUID and a positive timeout")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
