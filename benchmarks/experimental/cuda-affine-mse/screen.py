"""Pair a CUDA affine-MSE prototype with the installed NeXDE solver."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import compare_nexde as matched
from compare_representative_schedules import GPU_DRIVER, READOUT_CASES, READOUT_METHOD
from compare_representative_schedules import REFINEMENT, Run, WARMUP, worker as scheduled_worker


DEVELOPMENT_SEEDS = (106837, 106841, 106853)
PILOT_SEEDS = (106777,)
TARGET_RATIO = .94
TOTAL_RATIO = 1.
WARM_RATIO = 1.05
HERE = Path(__file__).resolve().parent
PROGRAMS = {"array-affine": None, "affine-ptx": HERE / "affine_mse.ptx",
            "affine-cubin": HERE / "affine_mse.sm120.cubin"}


def worker():
    method = sys.argv.index("--method") + 1
    mode = sys.argv[method]
    case = sys.argv[sys.argv.index("--case") + 1]
    default_emit = matched.emit
    selected = []
    if mode in PROGRAMS:
        from affine_mse import install

        selected = install(PROGRAMS[mode])
    sys.argv[method] = READOUT_METHOD if case in READOUT_CASES else "nexde"
    private_cache = os.environ.get("NEXDE_FRESH_MLX_CACHE")
    if private_cache is not None and any(Path(private_cache).iterdir()):
        raise RuntimeError("the timing worker must start with an empty MLX PTX cache")

    def emit(row):
        generated = (len(list(Path(private_cache).rglob("*.ptx"))) if private_cache is not None else None)
        default_emit({**row, "affine_groups": selected, "generated_mlx_ptx": generated})

    matched.emit = emit
    return scheduled_worker()


def run(args):
    import numpy as np

    target = matched.HERE / "target_suite.json"
    plan = json.loads(matched.FROZEN.read_text())
    cases = {spec["name"]: spec for spec in json.loads(target.read_text())["cases"]}
    seeds = DEVELOPMENT_SEEDS
    if args.pilot:
        cases = {name: cases[name] for name in ("heat1d-4096", "clamped-beam", "index1-dae")}
        seeds = PILOT_SEEDS
    candidates = (args.candidate,) if args.candidate is not None else tuple(PROGRAMS)
    modes = ("reference", *candidates)
    source = Path(__file__).resolve()
    programs = tuple(PROGRAMS[name] for name in candidates if PROGRAMS[name] is not None)
    inputs = (source, HERE / "affine_mse.py", HERE / "affine_mse.cu", *programs, Path(matched.__file__),
              matched.FROZEN, target, matched.HERE / "compare_representative_schedules.py",
              matched.HERE / "experimental/joint-readout/compare.py", matched.HERE / "target_cases.py",
              matched.HERE / "matched_adapters.py", GPU_DRIVER)
    physical = runpy.run_path(str(GPU_DRIVER))["physical_gpu"]()
    nvcc = subprocess.check_output(["/usr/local/cuda-13.0/bin/nvcc", "--version"], text=True).splitlines()[-1]
    matched.emit({"kind": "metadata", "scope": "pilot" if args.pilot else "development",
                  "device": "cuda", "gpu": physical, "nvcc": nvcc, "seeds": seeds,
                  "cases": tuple(cases), "modes": modes, "optimizer": "frozen Adam/staged inverse",
                  "direct_launch": True, "mlx_ptx_cache": args.cache, "wheel_sha256": matched.verify_wheel(args.wheel),
                  "versions": {key: version(key) for key in ("numpy", "nexde", "mlx")},
                  "gates": {"all_accuracy_and_target_pairs": True, "target_ratio": TARGET_RATIO,
                            "total_ratio": TOTAL_RATIO, "warm_ratio": WARM_RATIO},
                  "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}})
    matched.__file__ = str(source)
    pairs = {candidate: [] for candidate in candidates}
    trials = errors = 0
    for i, (name, spec) in enumerate(cases.items()):
        for j, seed in enumerate(seeds):
            start = (i + j) % len(modes)
            order = modes[start:] + modes[:start]
            with TemporaryDirectory(prefix="nexde-affine-mse-") as directory:
                rows, gradients = {}, {}
                for mode in order:
                    steps = WARMUP + REFINEMENT if name in READOUT_CASES else None
                    request = Run("cuda", args.wheel, args.timeout, dev_steps=steps)
                    gradient = Path(directory) / f"{mode}.npy"
                    if args.cache == "isolated":
                        cache = Path(directory) / f"{mode}-ptx"
                        cache.mkdir()
                        os.environ["MLX_PTX_CACHE_DIR"] = os.environ["NEXDE_FRESH_MLX_CACHE"] = str(cache)
                    row = matched._trial(request, mode, name, seed, gradient)
                    matched.emit(row)
                    rows[mode] = row
                    trials += 1
                    if row["status"] == "ok":
                        gradients[mode] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                for candidate in candidates:
                    pair = matched._pair(rows[candidate], rows["reference"], gradients, spec, plan)
                    if candidate in gradients and "reference" in gradients:
                        pair["setup_ratio"] = rows[candidate]["setup_s"] / rows["reference"]["setup_s"]
                        pair["affine_groups"] = len(rows[candidate]["affine_groups"])
                    pairs[candidate].append(pair)
                    matched.emit(pair)
    summaries = {}
    for candidate, records in pairs.items():
        qualified = [row for row in records if row["qualified"] and row["target_qualified"]]
        ratios = {key: median(row[key] for row in qualified) if qualified else None
                  for key in ("target_ratio", "setup_ratio", "total_ratio", "warm_ratio")}
        passed = (len(qualified) == len(records) and ratios["target_ratio"] <= TARGET_RATIO and
                  ratios["total_ratio"] <= TOTAL_RATIO and ratios["warm_ratio"] <= WARM_RATIO)
        summaries[candidate] = {"pairs": len(records), "qualified": len(qualified), "passed": passed, **ratios}
    matched.emit({"kind": "complete", "trials": trials, "errors": errors, "modes": summaries})
    return int(errors > 0)


def main():
    os.environ.update(MLX_USE_CUDA_GRAPHS="0", MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0",
                      CUDA_CACHE_DISABLE="1", JAX_ENABLE_COMPILATION_CACHE="false",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--candidate", choices=tuple(PROGRAMS))
    parser.add_argument("--cache", choices=("isolated", "inherited"), default="isolated")
    args = parser.parse_args()
    if args.timeout <= 0 or not args.wheel.is_absolute():
        parser.error("supply an absolute wheel path and a positive timeout")
    if not args.pilot and args.candidate is None:
        parser.error("select a candidate before scoring the development seeds")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
