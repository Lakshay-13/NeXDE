"""Compare the installed CUDA XLA route against MLX and PINNx on one NVIDIA GPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_nexde as matched


CASES = ("poisson1d", "heat1d-4096")
SEEDS = (82921, 82927, 82939)
METHODS = ("nexde-cuda-xla", "nexde", "mlx-ad", "mlx-jet-ad", "pinnx")


def _worker():
    from matched_adapters import PublicFit
    from nexde import MLP, Trainer

    delegated = matched._arm

    def build(method, case, device, dtype, controls, rates):
        if method != METHODS[0]:
            return delegated(method, case, device, dtype, controls, rates)
        model = MLP(case.widths, device="cuda-xla", dtype=dtype, parameters=case.weights,
                    coefficients=case.coefficients, hard_constraints=case.hard_constraints)
        gpu = model.backend.jax_device
        if gpu.platform != "gpu" or any(value.devices() != {gpu} for value in model._state()):
            raise RuntimeError("the CUDA XLA arm must place its full parameter state on the NVIDIA GPU")
        fit = PublicFit.__new__(PublicFit)
        fit.model, fit.backend = model, model.backend
        fit.trainer = Trainer(model, case.terms)
        return fit, lambda: gpu.memory_stats().get("peak_bytes_in_use")

    matched._arm = build
    return matched.main()


def main():
    if "--worker" in sys.argv:
        return _worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=300.)
    args = parser.parse_args()
    args.device, args.dev_steps = "cuda", None
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("select one physical GPU with CUDA_VISIBLE_DEVICES")
    target = matched.HERE/"target_suite.json"
    config = json.loads(matched.FROZEN.read_text())
    specs = {row["name"]:row for row in json.loads(target.read_text())["cases"]}
    inventory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,driver_version,compute_cap", "--format=csv,noheader"],
        text=True, timeout=10)
    paths = (Path(__file__), Path(matched.__file__), matched.FROZEN, target, matched.HERE/"pinnx_control.py",
             matched.HERE/"matched_adapters.py", matched.HERE/"matched_cases.py", matched.HERE/"cases.py")
    matched.emit({"kind": "metadata", "cases": CASES, "seeds": SEEDS, "methods": METHODS,
                  "frozen_run": True, "device": "cuda", "visible_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
                  "gpu_inventory": inventory.splitlines(), "wheel_sha256": matched.verify_wheel(args.wheel),
                  "versions": matched._versions(("nexde", "mlx", "numpy", "jax", "jaxlib", "pinnx")),
                  "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    matched.__file__ = __file__
    errors, rows = 0, 0
    for case_idx, case in enumerate(CASES):
        for index, seed in enumerate(SEEDS):
            offset = (case_idx+index) % len(METHODS)
            order = METHODS[offset:]+METHODS[:offset]
            if index % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-xla-cuda-") as tmp:
                trials, directions = {}, {}
                for method in order:
                    path = Path(tmp)/f"{method}.npy"
                    row = matched._trial(args, method, case, seed, path)
                    trials[method] = row
                    if row["status"] == "ok":
                        directions[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    matched.emit(row)
                    rows += 1
                for comparator in METHODS[1:]:
                    matched.emit(matched._pair(trials[METHODS[0]], trials[comparator], directions, specs[case], config))
    matched.emit({"kind": "complete", "trials": rows, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
