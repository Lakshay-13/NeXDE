"""Fresh installed-wheel screen for the CUDA augmented readout QR prototype."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import compare_nexde as matched


PREFIX_ROSTER = {
    "inverse-diffusion": (200,),
    "inverse-field": (0, 200),
    "condition-bundle": (0, 200),
    "index1-dae": (0, 200),
    "damped-oscillator": (200,),
    "clamped-beam": (200,),
    "caputo": (200,),
}
SEEDS = (105239, 105269, 105289)
ARMS = ("portable", "cusolver")
STEPS = 20
GATES = {"max_median_target_ratio": .95, "max_median_fresh_ratio": 1.,
         "max_median_warm_ratio": 1., "require_all_final_and_target_pairs": True}


class DeviceQR:
    def __init__(self, backend, columns):
        from nexde_cuda_qr_trial import solve

        self.solve = solve
        self.xp = backend.xp
        self.identity = self.xp.eye(columns, dtype=backend.dtype)
        self.zero = self.xp.zeros_like(self.identity[0])

    def __call__(self, jacobian, residual, damping):
        xp = self.xp
        matrix = xp.concatenate((jacobian, math.sqrt(damping) * self.identity))
        rhs = xp.concatenate((-residual, self.zero))
        result, info = self.solve(matrix.T, rhs)
        return xp.where(xp.all(info == 0), result[:jacobian.shape[1]], xp.nan)


def worker():
    from nexde import _readout

    method_index = sys.argv.index("--method") + 1
    arm, prefix = sys.argv[method_index].rsplit("-", 1)
    original = _readout._DampedQR
    count = 0

    def with_device_qr(backend, rows, columns, compiled):
        nonlocal count
        if backend.gpu_kernel != "cuda":
            raise RuntimeError("the CUDA QR screen requires native CUDA execution")
        count += 1
        return DeviceQR(backend, columns)

    if arm == "cusolver":
        _readout._DampedQR = with_device_qr
    elif arm != "portable":
        raise ValueError(f"unknown arm {arm!r}")
    root = matched.HERE / "experimental" / "joint-readout"
    sys.path.insert(0, str(root))
    screen = runpy.run_path(str(root / "screen.py"))
    ordinary = matched.emit

    def report(row):
        if arm == "cusolver" and not count:
            raise RuntimeError("no CUDA library factorization was used")
        ordinary({**row, "original_warm_s": row["warm_s"], "device_qr_objects": count,
                  "warm_s": row["warm_adam_and_readout_s"]})

    matched.emit = report
    sys.argv[method_index] = screen["method_name"](int(prefix))
    try:
        return screen["worker"]()
    finally:
        _readout._DampedQR = original


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(matched.FROZEN.read_text())
    manifest = matched.HERE / "target_suite.json"
    cases = {case["name"]: case for case in json.loads(manifest.read_text())["cases"]}
    source = Path(__file__).resolve()
    driver = matched.HERE / "experimental" / "gpu-readout" / "replay.py"
    physical = runpy.run_path(str(driver))["physical_gpu"]()
    assets = (source, source.with_name("cuda_qr.cpp"), source.with_name("build_qr.sh"),
              *source.parent.glob("nexde_cuda_qr_trial*.so"),
              Path(matched.__file__), manifest, matched.FROZEN, driver,
              matched.HERE / "experimental" / "joint-readout" / "screen.py",
              matched.HERE / "experimental" / "joint-readout" / "compare.py",
              matched.HERE / "target_cases.py", matched.HERE / "matched_adapters.py")
    matched.emit({"kind": "metadata", "scope": "development", "gpu": physical, "gates": GATES,
                  "versions": {name: version(name) for name in ("nexde", "mlx", "numpy")},
                  "wheel_sha256": matched.verify_wheel(args.wheel), "readout_steps": STEPS,
                  "seeds": SEEDS, "prefix_roster": PREFIX_ROSTER,
                  "sources": {asset.name: sha256(asset.read_bytes()).hexdigest() for asset in assets}})
    matched.__file__ = str(source)
    pairs = []
    errors = trials = 0
    for case_index, (name, prefixes) in enumerate(PREFIX_ROSTER.items()):
        for seed_index, seed in enumerate(SEEDS):
            for prefix in prefixes:
                order = ARMS if (case_index + seed_index + prefix // 200) % 2 else ARMS[::-1]
                with TemporaryDirectory(prefix="nexde-cusolver-qr-") as directory:
                    results, gradients = {}, {}
                    for arm in order:
                        method = f"{arm}-{prefix}"
                        output = Path(directory, method + ".npy")
                        run = SimpleNamespace(device="cuda", dev_steps=prefix + STEPS, timeout=90.)
                        row = matched._trial(run, method, name, seed, output)
                        trials += 1
                        results[arm] = row
                        matched.emit(row)
                        if row["status"] == "ok":
                            gradients[method] = np.load(output, allow_pickle=False)
                        else:
                            errors += 1
                    pair = matched._pair(results["cusolver"], results["portable"], gradients,
                                         cases[name], cfg)
                    pairs.append(pair)
                    matched.emit(pair)
    qualified = [row for row in pairs if row["qualified"] and row["target_qualified"]]
    ratios = {metric: median(row[metric] for row in qualified) if qualified else None
              for metric in ("target_ratio", "total_ratio", "warm_ratio")}
    passed = bool(len(qualified) == len(pairs) and ratios["target_ratio"] <= GATES["max_median_target_ratio"]
                  and ratios["total_ratio"] <= GATES["max_median_fresh_ratio"]
                  and ratios["warm_ratio"] <= GATES["max_median_warm_ratio"])
    matched.emit({"kind": "complete", "trials": trials, "errors": errors, "pairs": len(pairs),
                  "qualified_pairs": len(qualified), "candidate_passed": passed, **ratios})
    return int(errors > 0)


if __name__ == "__main__":
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      JAX_ENABLE_COMPILATION_CACHE="false", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    raise SystemExit(worker() if "--worker" in sys.argv else main())
