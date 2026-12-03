"""Replay the eager Metal stencil through two installed wheels and compiled controls."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import runpy
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
BENCHMARKS = Path(os.environ.get("NEXDE_BENCHMARKS", HERE.parents[1])).resolve()
sys.path.insert(0, str(BENCHMARKS))
import compare_nexde as matched
from compare_representative_schedules import Run


CASES = ("poisson1d", "poisson2d-4096", "heat1d-8192", "clamped-beam", "damped-oscillator",
         "inverse-diffusion", "index1-dae")
SEEDS = (108061, 108067, 108089)
REFERENCE, CANDIDATE, COMPILED = "dev23-eager", "dev24-eager", "dev24-compiled"


def _state_hashes(trainer):
    result = {}
    with trainer.backend.scope():
        for name, arrays in (("parameter", trainer.model._state()), ("adam_m", trainer.m), ("adam_v", trainer.v)):
            digest = sha256()
            for array in arrays:
                data = np.asarray(trainer.backend.host(array))
                digest.update(repr((data.shape, data.dtype.str)).encode())
                digest.update(data.tobytes())
            result[name] = digest.hexdigest()
    return result


def worker():
    import matched_adapters

    default_arm, default_emit = matched._arm, matched.emit
    metadata = {}

    def arm(method, case, device, dtype, controls, rates):
        if method not in (REFERENCE, CANDIDATE, COMPILED):
            return default_arm(method, case, device, dtype, controls, rates)
        trainer = matched_adapters.Trainer

        def configure(*args, **kwargs):
            return trainer(*args, **{**kwargs, "compile": method == COMPILED})

        matched_adapters.Trainer = configure
        try:
            fit, peak = default_arm("nexde", case, device, dtype, controls, rates)
        finally:
            matched_adapters.Trainer = trainer
        metadata["trainer"] = fit.trainer
        return fit, peak

    def emit(row):
        if metadata:
            trainer = metadata["trainer"]
            row = {**row, "state_sha256": _state_hashes(trainer),
                   "accelerated_groups": [group.plan.keys for group in trainer.groups
                                          if getattr(group, "accelerator", None) is not None]}
        default_emit(row)

    matched._arm, matched.emit = arm, emit
    return matched.main()


def run(args):
    target = BENCHMARKS / "target_suite.json"
    specs = {item["name"]: item for item in json.loads(target.read_text())["cases"]}
    cfg = json.loads(matched.FROZEN.read_text())
    tools = runpy.run_path(str(BENCHMARKS / "experimental/joint-readout/compare_cache_wheels.py"))
    environments = {name: tools["verify"](*env) for name, env in (("reference", args.reference), ("candidate", args.candidate))}
    old, new = environments.values()
    if (old["versions"]["nexde"], new["versions"]["nexde"]) != ("0.9.4.dev23", "0.9.4.dev24"):
        raise RuntimeError("supply the dev23 and dev24 wheels in order")
    if old["python"] != new["python"] or any(old["versions"][key] != new["versions"][key]
                                             for key in old["versions"] if key != "nexde"):
        raise RuntimeError("the installed environments must use the same interpreter and runtime versions")
    cases = (args.case,) if args.case else CASES
    matched.emit({"kind": "metadata", "device": "metal", "dtype": "float32", "seeds": SEEDS, "cases": cases,
                  "steps": cfg["steps"], "environments": environments,
                  "platform": platform.platform(), "processor": subprocess.check_output(
                      ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                  "gate": {"minimum_pairs": len(CASES) * len(SEEDS), "median_maximum": .85,
                           "identical_state_and_validation": True},
                  "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in
                                    (Path(__file__), target, matched.FROZEN, Path(matched.__file__),
                                     BENCHMARKS / "target_cases.py", BENCHMARKS / "matched_adapters.py")}})
    matched.__file__ = str(Path(__file__))
    results, errors = [], 0
    with TemporaryDirectory(prefix="nexde-eager-metal-") as temporary:
        for i, case in enumerate(cases):
            controls = ("mlx-jet-ad", "mlx-ad-eager") if case == "clamped-beam" else ("mlx-ad", "mlx-jet-ad")
            methods = (CANDIDATE, REFERENCE, COMPILED, *controls)
            for seed_index, seed in enumerate(SEEDS):
                offset = (i + seed_index) % len(methods)
                order = methods[offset:] + methods[:offset]
                if seed_index % 2:
                    order = order[::-1]
                trials, gradients = {}, {}
                for name in order:
                    environment = args.reference if name == REFERENCE else args.candidate
                    options = Run("metal", environment[1], args.timeout)
                    gradient = Path(temporary) / f"{name}.npy"
                    row = tools["installed_trial"](environment[0], options, name, case, seed, gradient)
                    matched.emit(row)
                    trials[name] = row
                    if row["status"] == "ok":
                        gradients[name] = np.load(gradient, allow_pickle=False)
                    else:
                        errors += 1
                for label in (CANDIDATE, COMPILED):
                    for control in (REFERENCE, *controls):
                        a, b = trials[label], trials[control]
                        pair = matched._pair(a, b, gradients, specs[case], cfg)
                        if a["status"] == b["status"] == "ok" and control == REFERENCE:
                            pair["identical_state_and_validation"] = (
                                a["state_sha256"] == b["state_sha256"] and a["validation"] == b["validation"]
                                and a["final_loss"] == b["final_loss"])
                        matched.emit(pair)
                        if label == CANDIDATE and control == REFERENCE:
                            results.append(pair)
    comparable = [row for row in results if row.get("qualified") and row.get("target_qualified")]
    ratios = {clock: median(row[clock] for row in comparable) if comparable else None
              for clock in ("total_ratio", "warm_ratio", "target_ratio")}
    gate = (not errors and len(comparable) == len(CASES) * len(SEEDS)
            and all(row.get("identical_state_and_validation") for row in comparable)
            and all(ratio <= .85 for ratio in ratios.values()))
    matched.emit({"kind": "complete", "errors": errors, "pairs": len(results), "comparable": len(comparable),
                  "identical": sum(row.get("identical_state_and_validation", False) for row in results),
                  "passes": gate, **ratios})
    return int(bool(errors or (not args.case and not gate)))


def main():
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      MLX_ENABLE_TF32="0", JAX_ENABLE_COMPILATION_CACHE="false")
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate"):
        parser.add_argument(f"--{name}", nargs=2, type=Path, required=True, metavar=("PYTHON", "WHEEL"))
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--timeout", default=220., type=float)
    args = parser.parse_args()
    if args.timeout <= 0 or any(not p.is_absolute() for p in (*args.candidate, *args.reference)):
        parser.error("supply absolute interpreter and wheel paths and a positive timeout")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
