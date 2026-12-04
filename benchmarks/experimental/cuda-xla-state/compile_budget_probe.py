"""Compare GPU autotuning budgets at a fixed measured optimizer workload."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compact_probe as compact
import coordinate_confirm
from compare_nexde import _pair, _trial, _versions, emit, FROZEN, verify_wheel

CASES = ("caputo", "condition-bundle", "inverse-field", "index1-dae")
SEED = 108353
BASE = "coordinate-default"
CANDIDATE = "coordinate-no-autotune"
CONTROLS = ("jax-default", "jax-command-buffers", "jax-no-autotune")
METHODS = (BASE, CANDIDATE, *CONTROLS)
ALIASES = {BASE: "xla-dynamic-capture", CANDIDATE: "xla-dynamic-capture",
           "jax-default": "jax-jet-ad-cuda", "jax-command-buffers": "jax-jet-ad-cuda-capture",
           "jax-no-autotune": "jax-jet-ad-cuda-capture"}


def worker():
    slot = sys.argv.index("--method") + 1
    method = sys.argv[slot]
    if method in (BASE, CANDIDATE):
        coordinate_confirm.install()
    if method in (CANDIDATE, "jax-no-autotune"):
        import jax

        compile_jit = jax.jit

        def without_autotuning(*args, **kwargs):
            options = kwargs.pop("compiler_options", None)
            return compile_jit(*args, compiler_options={**(options or {}), "xla_gpu_autotune_level": 0}, **kwargs)

        jax.jit = without_autotuning
    sys.argv[slot] = ALIASES[method]
    return compact.worker()


def run(args):
    import compare_nexde as matched

    specification = Path(FROZEN).with_name("target_suite.json")
    cases = {item["name"]: item for item in json.loads(specification.read_text())["cases"]}
    plan = json.loads(FROZEN.read_text())
    gpu = subprocess.check_output(["nvidia-smi", "--id", os.environ["CUDA_VISIBLE_DEVICES"],
                                   "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                  text=True, timeout=10).strip()
    sources = (Path(__file__), Path(compact.__file__), Path(coordinate_confirm.__file__),
               Path(matched.__file__), FROZEN, specification)
    emit({"kind": "metadata", "cases": CASES, "seed": SEED, "methods": METHODS, "steps": plan["steps"],
          "gpu": gpu, "platform": platform.platform(), "wheel_sha256": verify_wheel(args.wheel),
          "wheel": args.wheel.name, "versions": _versions(("nexde", "jax", "jaxlib", "numpy")),
          "command_buffers": compact.COMMANDS, "aliases": ALIASES,
          "inputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}})
    matched.__file__ = __file__
    args.device, args.dev_steps = "cuda", None
    errors = count = 0
    with TemporaryDirectory(prefix="nexde-compile-budget-") as directory:
        for i, name in enumerate(CASES):
            methods = METHODS[i:] + METHODS[:i]
            records, gradients = {}, {}
            for method in reversed(methods) if i % 2 else methods:
                path = Path(directory, f"{method}.npy")
                row = _trial(args, method, name, SEED, path)
                if row["status"] == "ok":
                    if row["observed_updates"] != plan["steps"]:
                        raise RuntimeError(f"{method} did not complete the declared update budget")
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    errors += 1
                count += 1
                records[method] = row
                emit(row)
            for candidate, controls in ((BASE, CONTROLS), (CANDIDATE, (*CONTROLS, BASE))):
                for comparator in controls:
                    emit(_pair(records[candidate], records[comparator], gradients, cases[name], plan))
    emit({"kind": "complete", "trials": count, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180.)
    options = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        parser.error("select one NVIDIA GPU by UUID")
    raise SystemExit(run(options))
