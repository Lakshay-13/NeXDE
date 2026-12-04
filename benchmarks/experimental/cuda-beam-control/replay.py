"""Retry the three compiled beam control timeouts with a longer observation budget."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import compare_nexde as matched


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "cuda-xla-coupled" / "installed.py"
CASE = "clamped-beam"
SEEDS = (80311, 80317, 80329)
CANDIDATE, CONTROL = "xla-default", "mlx-ad"
LIMITS = {CANDIDATE: 90, CONTROL: 420}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device.startswith("GPU-") or "," in device:
        parser.error("select one physical NVIDIA GPU by UUID")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", NVIDIA_TF32_OVERRIDE="0",
                      NEXDE_RECORD_ADAM_DISPATCH="1")
    cfg = json.loads(matched.FROZEN.read_text())
    workloads = matched.HERE / "target_suite.json"
    spec = next(v for v in json.loads(workloads.read_text())["cases"] if v["name"] == CASE)
    wheel = matched.verify_wheel(args.wheel)
    versions = matched._versions(("nexde", "jax", "jaxlib", "numpy", "mlx"))
    if versions["nexde"] != "0.9.4.dev43":
        parser.error("install the original NeXDE CUDA panel wheel")
    sources = (ORIGINAL, Path(__file__), HERE / "PLAN.md", workloads, matched.FROZEN,
               Path(matched.__file__), matched.HERE / "matched_adapters.py")
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    matched.emit(dict(kind="metadata", case=CASE, seeds=SEEDS, methods=(CANDIDATE, CONTROL),
                      timeout_s=LIMITS, steps=cfg["steps"], require_observed_updates=True,
                      gpu=gpu, wheel=args.wheel.name, wheel_sha256=wheel, versions=versions,
                      inputs_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in sources}))
    matched.__file__ = str(ORIGINAL)
    trials = errors = 0
    with TemporaryDirectory(prefix="nexde-beam-control-") as scratch:
        for index, seed in enumerate(SEEDS):
            order = (CANDIDATE, CONTROL) if index % 2 == 0 else (CONTROL, CANDIDATE)
            rows, gradients = {}, {}
            for method in order:
                settings = SimpleNamespace(device="cuda", dev_steps=None, timeout=LIMITS[method])
                path = Path(scratch) / f"{method}.npy"
                row = matched._trial(settings, method, CASE, seed, path)
                if row["status"] == "ok":
                    gradients[method] = np.load(path, allow_pickle=False)
                else:
                    row["reason"] = row["reason"].replace(str(ORIGINAL.parent.parent.parent), "<checkout>")
                    row["reason"] = row["reason"].replace(scratch, "<scratch>")
                    if "timed out" in row["reason"]:
                        row["reason"] = f"worker timed out after {LIMITS[method]} seconds"
                    errors += 1
                matched.emit(row)
                rows[method] = row
                trials += 1
            matched.emit(matched._pair(rows[CANDIDATE], rows[CONTROL], gradients, spec, cfg, require_observed=True))
            if errors:
                break
    matched.emit(dict(kind="complete", trials=trials, errors=errors))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
