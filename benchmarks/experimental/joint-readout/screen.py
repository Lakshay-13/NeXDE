"""Screen shorter readout schedules on development seeds, outside the frozen score."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as staged  # noqa: E402


CASES = ("poisson1d", "damped-oscillator", "condition-bundle", "index1-dae", *staged.CASES)
SEEDS = (97511, 97519, 97541)
PREFIXES = (0, 50, 100, 200)
BLOCK = 50


def method_name(prefix):
    return f"{staged.CANDIDATE}-{prefix}"


def worker():
    matched = staged.matched
    default_worker = matched._worker

    def fit(args, config, spec):
        return default_worker(args, {**config, "batch_updates": BLOCK}, spec)

    matched._worker = fit
    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    if not method.startswith(f"{staged.CANDIDATE}-"):
        return staged.worker()
    prefix = int(method.rsplit("-", 1)[-1])
    if prefix not in PREFIXES:
        raise ValueError("the Adam prefix is outside the development roster")
    default_emit = matched.emit

    def emit(row):
        if prefix == 0:
            # Pure readout has one block. Its inner timing excludes its first update.
            row["warm_s"] = row["warm_adam_and_readout_s"] = row["readout_warm_s"]
        default_emit({**row, "adam_prefix": prefix})

    matched.emit = emit
    staged.WARMUP = prefix
    sys.argv[index] = staged.CANDIDATE
    return staged.worker()


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")

    matched = staged.matched
    source = matched.HERE / "experimental" / "gpu-readout" / "replay.py"
    physical = runpy.run_path(str(source))["physical_gpu"]()
    config = json.loads(matched.FROZEN.read_text())
    manifest = matched.HERE / "target_suite.json"
    specs = {case["name"]: case for case in json.loads(manifest.read_text())["cases"]}
    methods = ("nexde", *(method_name(prefix) for prefix in PREFIXES))
    sources = (Path(__file__), Path(staged.__file__), Path(matched.__file__), matched.FROZEN, manifest,
               source, *(matched.HERE / f for f in ("matched_cases.py", "target_cases.py", "matched_adapters.py",
                                                    "matched_targets.py", "summarize_matched.py")))
    matched.emit({"kind": "metadata", "scope": "development", "device": "cuda", "gpu": physical,
                  "cases": CASES, "seeds": SEEDS, "prefixes": PREFIXES, "readout_updates": staged.REFINEMENT,
                  "adam_block_updates": BLOCK, "adam_control_updates": config["steps"],
                  "validation_every": config["validation_every"],
                  "wheel_sha256": matched.verify_wheel(args.wheel), "versions": staged.versions(),
                  "sources_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}})
    matched.__file__ = __file__
    total = errors = 0
    for i, name in enumerate(CASES):
        for j, seed in enumerate(SEEDS):
            offset = (i + j) % len(methods)
            order = methods[offset:] + methods[:offset]
            if j % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-readout-screen-") as directory:
                results, gradients = {}, {}
                for method in order:
                    gradient = Path(directory) / f"{method}.npy"
                    steps = None if method == "nexde" else int(method.rsplit("-", 1)[-1]) + staged.REFINEMENT
                    trial = SimpleNamespace(device="cuda", dev_steps=steps, timeout=args.timeout)
                    row = matched._trial(trial, method, name, seed, gradient)
                    if row["status"] == "ok":
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    total += 1
                    results[method] = row
                    matched.emit(row)
                for method in methods[1:]:
                    matched.emit(matched._pair(results[method], results["nexde"], gradients, specs[name], config))
    matched.emit({"kind": "complete", "trials": total, "errors": errors})
    return int(errors > 0)


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", PYTORCH_ENABLE_MPS_FALLBACK="0",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
