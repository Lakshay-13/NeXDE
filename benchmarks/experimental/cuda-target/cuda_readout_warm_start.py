"""Screen joint-readout warm starts with a fixed Adam and validation schedule."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from compare_nexde import FROZEN, HERE, _pair, _trial, emit, verify_wheel


CASES = ("poisson1d", "inverse-diffusion", "damped-oscillator", "clamped-beam",
         "caputo", "condition-bundle", "inverse-field", "index1-dae")
SEEDS = (99817, 99823, 99829)
PREFIX = {"adam": 0, "readout-1": 1, "readout-3": 3}


class WarmStartFit:
    def __init__(self, arm, terms, updates):
        self.arm = arm
        self.terms = terms
        self.updates = updates
        self.readout = None
        self.setup = None
        self.seconds = None

    def initial(self):
        return self.arm.initial()

    def prediction(self, points):
        return self.arm.prediction(points)

    def synchronize(self):
        return self.arm.synchronize()

    def fit(self, steps, rate):
        if self.readout is None:
            from nexde import Trainer

            start = perf_counter()
            self.readout = Trainer(self.arm.model, self.terms, optimizer="readout")
            self.synchronize()
            self.setup = perf_counter() - start
            self.readout.fit(self.updates, record_every=self.updates)
            self.synchronize()
            self.seconds = perf_counter() - start - self.setup
        self.arm.fit(steps, rate)


def worker():
    import compare_nexde as matched

    index = sys.argv.index("--method") + 1
    method = sys.argv[index]
    sys.argv[index] = "nexde"
    warm = None
    default_arm, default_emit = matched._arm, matched.emit

    def build(method, case, device, dtype, controls, rates):
        nonlocal warm
        arm, peak = default_arm(method, case, device, dtype, controls, rates)
        warm = WarmStartFit(arm, case.terms, PREFIX[selection])
        return warm, peak

    def result(row):
        default_emit({**row, "readout_updates": warm.updates,
                      "readout_accepted_updates": warm.readout._readout.accepted,
                      "readout_prepare_s": warm.setup, "readout_fit_s": warm.seconds})

    selection = method
    if PREFIX[selection]:
        matched._arm, matched.emit = build, result
    return matched.main()


def run(args):
    import compare_nexde as matched
    import numpy as np

    target = HERE / "target_suite.json"
    cases = {case["name"]: case for case in json.loads(target.read_text())["cases"]}
    cfg = json.loads(FROZEN.read_text())
    sources = (Path(__file__), Path(matched.__file__), FROZEN, target,
               HERE / "target_cases.py", HERE / "matched_adapters.py")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--id", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version",
         "--format=csv,noheader"], text=True, timeout=10).strip()
    emit({"kind": "metadata", "nexde": version("nexde"), "mlx": version("mlx"), "gpu": gpu,
          "wheel_sha256": verify_wheel(args.wheel), "cases": CASES, "seeds": SEEDS, "prefix": PREFIX,
          "adam_updates": cfg["steps"], "observations_every_adam_updates": cfg["validation_every"],
          "selection": {"all_accuracy_pairs": True, "minimum_pooled_target_saving": .05,
                        "maximum_pooled_fresh_regression": .05},
          "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}})
    params = SimpleNamespace(device="cuda", dev_steps=None, timeout=args.timeout)
    matched.__file__ = str(Path(__file__).resolve())
    methods = tuple(PREFIX)
    errors = trials = 0
    for case_index, case in enumerate(CASES):
        for seed_index, seed in enumerate(SEEDS):
            pivot = (case_index + seed_index) % len(methods)
            order = methods[pivot:] + methods[:pivot]
            if seed_index % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-readout-warm-start-") as folder:
                rows, gradients = {}, {}
                for method in order:
                    path = Path(folder, method + ".npy")
                    row = _trial(params, method, case, seed, path)
                    rows[method] = row
                    if row["status"] == "ok":
                        gradients[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    emit(row)
                    trials += 1
                if len(gradients) == len(methods):
                    for method in methods[1:]:
                        emit(_pair(rows[method], rows["adam"], gradients, cases[case], cfg))
    emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.)
    sys.exit(run(parser.parse_args()))
