"""Compare installed CUDA graph and eager fits at the same Adam and readout budgets."""

import argparse
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
from statistics import median
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
sys.path.insert(0, str(BENCHMARKS))

import compare_nexde as matched
from compare_representative_schedules import GPU_DRIVER, READOUT_CASES, READOUT_METHOD
from compare_representative_schedules import REFINEMENT, Run, WARMUP, worker as staged_worker


COMPILED = "dev21-graph"
EAGER = "dev21-eager"
NATIVE = "dev22-eager"
EAGER_READOUT = "dev22-eager-readout"
METHODS = (COMPILED, EAGER, NATIVE)
CASES = ("poisson1d", "heat1d-4096", "poisson2d-8192", "clamped-beam", "index1-dae",
         "inverse-diffusion", "caputo")
SEEDS = (106877, 106891)
PILOT = (("heat1d-4096",), (106873,))
READOUT_PILOT_SEEDS = (106879,)


def worker():
    import matched_adapters

    argument = sys.argv.index("--method") + 1
    method = sys.argv[argument]
    name = sys.argv[sys.argv.index("--case") + 1]
    cache = Path(os.environ["MLX_PTX_CACHE_DIR"])
    if any(cache.iterdir()):
        raise RuntimeError("each timing worker needs an empty MLX PTX directory")

    default_trainer, emit = matched_adapters.Trainer, matched.emit
    counts = {}

    def trainer(model, terms, **options):
        if method != COMPILED:
            options["compile"] = False
        result = default_trainer(model, terms, **options)
        counts["activation_kernels"] = sum(getattr(group, "accelerator", None) is not None
                                           for group in result.groups)
        counts["affine_groups"] = sum(getattr(group, "affine_mse", None) is not None
                                      for group in result.groups)
        counts["adam_graph_compilation"] = result.compiled
        return result

    def collect(row):
        emit({**row, **counts, "generated_mlx_ptx": sum(1 for _ in cache.rglob("*.ptx"))})

    matched_adapters.Trainer, matched.emit = trainer, collect
    if method == EAGER_READOUT:
        import nexde

        # The staged runner constructs its readout through the public Trainer.
        nexde.Trainer = partial(nexde.Trainer, compile=False)
    sys.argv[argument] = READOUT_METHOD if name in READOUT_CASES else "nexde"
    return staged_worker()


def run(args):
    import numpy as np

    target = BENCHMARKS / "target_suite.json"
    plan = json.loads(matched.FROZEN.read_text())
    specs = {row["name"]: row for row in json.loads(target.read_text())["cases"]}
    tool = BENCHMARKS / "experimental/joint-readout/compare_cache_wheels.py"
    helpers = runpy.run_path(str(tool))
    env = {label: helpers["verify"](*files)
           for label, files in (("reference", args.reference), ("candidate", args.candidate))}
    reference, candidate = env.values()
    if reference["versions"]["nexde"] != "0.9.4.dev21" or candidate["versions"]["nexde"] != "0.9.4.dev22":
        raise RuntimeError("the screen requires the declared reference and candidate wheel versions")
    if reference["python"] != candidate["python"] or any(
        version != candidate["versions"][name]
        for name, version in reference["versions"].items() if name != "nexde"
    ):
        raise RuntimeError("the wheel arms need matching Python and runtime versions")

    cases, seeds = PILOT if args.pilot else (CASES, SEEDS)
    methods, candidate_method, controls = METHODS, NATIVE, (COMPILED, EAGER)
    scope = "pilot" if args.pilot else "development"
    if args.readout_pilot:
        cases, seeds = READOUT_CASES, READOUT_PILOT_SEEDS
        methods, candidate_method, controls = (NATIVE, EAGER_READOUT), EAGER_READOUT, (NATIVE,)
        scope = "readout-pilot"
    driver = Path(__file__).resolve()
    inputs = (driver, target, matched.FROZEN, GPU_DRIVER, tool, Path(matched.__file__),
              *(BENCHMARKS / name for name in ("compare_representative_schedules.py", "matched_adapters.py",
                                               "target_cases.py", "experimental/joint-readout/compare.py")))
    matched.emit({"kind": "metadata", "scope": scope, "device": "cuda",
                  "gpu": runpy.run_path(str(GPU_DRIVER))["physical_gpu"](), "seeds": seeds, "cases": cases,
                  "methods": methods, "environments": env, "mlx_ptx_cache": "isolated", "launch": "direct",
                  "inverse_schedule": {"adam": WARMUP, "readout": REFINEMENT,
                                       "eager_readout": [EAGER_READOUT] if args.readout_pilot else []},
                  "inputs_sha256": {str(path.relative_to(BENCHMARKS)): sha256(path.read_bytes()).hexdigest()
                                    for path in inputs}})
    matched.__file__ = str(driver)
    trials = errors = 0
    pairs = {control: [] for control in controls}
    for i, name in enumerate(cases):
        for j, seed in enumerate(seeds):
            first = (i + j) % len(methods)
            order = methods[first:] + methods[:first]
            if j % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-eager-screen-") as scratch:
                rows, gradients = {}, {}
                for method in order:
                    python, wheel = args.candidate if method in (NATIVE, EAGER_READOUT) else args.reference
                    cache = Path(scratch) / (method + "-ptx")
                    cache.mkdir()
                    os.environ["MLX_PTX_CACHE_DIR"] = str(cache)
                    gradient = Path(scratch) / (method + ".npy")
                    steps = WARMUP + REFINEMENT if name in READOUT_CASES else None
                    config = Run("cuda", wheel, args.timeout, dev_steps=steps)
                    row = helpers["installed_trial"](python, config, method, name, seed, gradient)
                    rows[method] = row
                    trials += 1
                    if row["status"] == "ok":
                        gradients[method] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                    matched.emit(row)
                for control, results in pairs.items():
                    test, baseline = rows[candidate_method], rows[control]
                    pair = matched._pair(test, baseline, gradients, specs[name], plan)
                    if pair["qualified"]:
                        a = test.get("warm_adam_and_readout_s", test["warm_s"])
                        b = baseline.get("warm_adam_and_readout_s", baseline["warm_s"])
                        pair["warm_all_phases_ratio"] = a / b
                    results.append(pair)
                    matched.emit(pair)

    metrics = ("total_ratio", "warm_ratio", "warm_all_phases_ratio", "target_ratio")
    comparison = {}
    for control, results in pairs.items():
        qualified = [r for r in results if r["qualified"] and r["target_qualified"]]
        comparison[control] = {"pairs": len(results), "qualified": len(qualified),
                               **{key: median(r[key] for r in qualified) if qualified else None for key in metrics}}
    if args.readout_pilot:
        graph = comparison[NATIVE]
        faster = graph["target_ratio"] is not None and graph["target_ratio"] <= .85
    else:
        graph, eager = (comparison[name] for name in (COMPILED, EAGER))
        faster = (graph["target_ratio"] is not None and graph["target_ratio"] <= .85
                  and graph["total_ratio"] <= .95 and eager["warm_ratio"] is not None and eager["warm_ratio"] <= .95)
    passed = faster and not errors and all(row["pairs"] == row["qualified"] for row in comparison.values())
    matched.emit({"kind": "complete", "trials": trials, "errors": errors, "comparison": comparison,
                  "passed": passed})
    return int(errors != 0)


def main():
    os.environ.update(MLX_ENABLE_TF32="0", NVIDIA_TF32_OVERRIDE="0", CUDA_CACHE_DISABLE="1",
                      MLX_USE_CUDA_GRAPHS="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("reference", "candidate"):
        parser.add_argument(f"--{arm}", type=Path, nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    pilot = parser.add_mutually_exclusive_group()
    pilot.add_argument("--pilot", action="store_true")
    pilot.add_argument("--readout-pilot", action="store_true")
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    if args.timeout <= 0 or not all(path.is_absolute() for path in (*args.reference, *args.candidate)):
        parser.error("provide absolute wheel and Python paths and a positive timeout")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
