"""Compare predeclared early Adam schedules with a fixed inverse readout phase."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import compare_nexde as frozen
from compare_representative_schedules import READOUT, READOUT_CASES, READOUT_METHOD, REFINEMENT, WARMUP


SEEDS = (100003, 100019, 100043)
ADAM_TAIL = ((1000, .00075), (1300, .0002))
SCHEDULES = {
    "stock": ((0, .003), *ADAM_TAIL),
    "double": ((0, .006), (400, .003), *ADAM_TAIL),
    "pulse": ((0, .009), (200, .006), (600, .003), *ADAM_TAIL),
}
GATES = {
    "all_final_accuracy_pairs": True, "all_target_pairs": True,
    "max_median_target_ratio": .95, "max_median_fresh_ratio": 1.05, "max_median_warm_ratio": 1.03,
}


@dataclass(frozen=True)
class Process:
    device: str
    timeout: float
    dev_steps: int | None = None


def worker():
    method_index = sys.argv.index("--method") + 1
    schedule = SCHEDULES[sys.argv[method_index]]
    case = sys.argv[sys.argv.index("--case") + 1]
    ordinary_worker = frozen._worker

    def worker_with_rates(args, cfg, spec):
        return ordinary_worker(args, {**cfg, "learning_rates": schedule}, spec)

    frozen._worker = worker_with_rates
    if case in READOUT_CASES:
        sys.argv[method_index] = READOUT_METHOD
        sys.path.insert(0, str(READOUT))
        return runpy.run_path(str(READOUT / "compare.py"))["worker"]()
    sys.argv[method_index] = "nexde"
    return frozen.main()


def run(args):
    import numpy as np

    config = json.loads(frozen.FROZEN.read_text())
    manifest = frozen.HERE / "target_suite.json"
    cases = {entry["name"]: entry for entry in json.loads(manifest.read_text())["cases"]}
    assert tuple(map(tuple, config["learning_rates"])) == SCHEDULES["stock"]
    source = (Path(__file__), Path(frozen.__file__), frozen.FROZEN, manifest, READOUT / "compare.py",
              frozen.HERE / "target_cases.py", frozen.HERE / "matched_adapters.py")
    device = subprocess.check_output(
        ["nvidia-smi", "--id", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version,compute_cap",
         "--format=csv,noheader"], text=True, timeout=10).strip()
    frozen.emit({"kind": "metadata", "nexde": version("nexde"), "mlx": version("mlx"), "gpu": device,
                 "wheel_sha256": frozen.verify_wheel(args.wheel), "cases": list(cases), "seeds": SEEDS,
                 "schedules": SCHEDULES, "gates": GATES, "readout_cases": READOUT_CASES,
                 "readout_schedule": [WARMUP, REFINEMENT],
                 "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in source}})
    frozen.__file__ = str(Path(__file__).resolve())
    settings = Process("cuda", args.timeout)
    methods = tuple(SCHEDULES)
    errors = trials = 0
    for case_index, (case, spec) in enumerate(cases.items()):
        params = replace(settings, dev_steps=WARMUP + REFINEMENT) if case in READOUT_CASES else settings
        for seed_index, seed in enumerate(SEEDS):
            pivot = (case_index + seed_index) % len(methods)
            order = methods[pivot:] + methods[:pivot]
            if seed_index % 2:
                order = order[::-1]
            with TemporaryDirectory(prefix="nexde-rate-") as folder:
                rows, gradients = {}, {}
                for method in order:
                    path = Path(folder, method + ".npy")
                    row = frozen._trial(params, method, case, seed, path)
                    rows[method] = row
                    if row["status"] == "ok":
                        gradients[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    frozen.emit(row)
                    trials += 1
                if len(gradients) == len(methods):
                    for method in methods[1:]:
                        frozen.emit(frozen._pair(rows[method], rows["stock"], gradients, spec, config))
    frozen.emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.)
    sys.exit(run(parser.parse_args()))
