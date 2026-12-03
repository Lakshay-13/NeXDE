"""Replay scheduled and manually stepped installed fits on frozen equations."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import compare_nexde as matched


WORKLOADS = {"cpu": ("poisson1d", "clamped-beam"), "metal": ("heat1d-4096", "caputo"),
             "cuda": ("heat1d-4096", "caputo")}
SEEDS = (100151, 100153, 100169)
METHODS = ("manual", "native")


def worker():
    index = sys.argv.index("--method") + 1
    explicit = sys.argv[index] == "native"
    sys.argv[index] = "nexde"
    build = matched._arm

    def arm(method, case, device, dtype, controls, rates):
        fit, peak = build(method, case, device, dtype, controls, rates)
        fit.trainer.lr_schedule = rates

        def step(count, _):
            fit.trainer.fit(count, record_every=count)

        fit.fit = step
        return fit, peak

    if explicit:
        matched._arm = arm
    return matched.main()


def run(wheel, devices):
    source = Path(__file__).resolve()
    config = json.loads(matched.FROZEN.read_text())
    manifest = matched.HERE / "target_suite.json"
    cases = {spec["name"]: spec for spec in json.loads(manifest.read_text())["cases"]}
    workloads = {device: WORKLOADS[device] for device in devices}
    matched.emit({"kind": "metadata", "nexde": version("nexde"), "wheel_sha256": matched.verify_wheel(wheel),
                  "workloads": workloads, "seeds": SEEDS, "methods": METHODS,
                  "schedule": config["learning_rates"],
                  "driver_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                                    for path in (source, Path(matched.__file__), matched.FROZEN, manifest)}})
    matched.__file__ = str(source)
    failures = runs = 0
    for device, problems in workloads.items():
        params = SimpleNamespace(device=device, dev_steps=None, timeout=90.)
        for case_index, case in enumerate(problems):
            for seed_index, seed in enumerate(SEEDS):
                order = METHODS if (case_index + seed_index) % 2 == 0 else METHODS[::-1]
                rows, gradients = {}, {}
                with TemporaryDirectory(prefix="nexde-scheduled-replay-") as temp:
                    for method in order:
                        path = Path(temp, method + ".npy")
                        row = matched._trial(params, method, case, seed, path)
                        matched.emit(row)
                        runs += 1
                        rows[method] = row
                        if row["status"] == "ok":
                            gradients[method] = np.load(path, allow_pickle=False)
                if len(gradients) != len(METHODS):
                    failures += 1
                    continue
                native, manual = rows["native"], rows["manual"]
                pair = matched._pair(native, manual, gradients, cases[case], config)
                exact = (native["final_loss"] == manual["final_loss"] and native["validation"] == manual["validation"]
                         and np.array_equal(gradients["native"], gradients["manual"]))
                failures += not exact or not pair["qualified"] or not pair["target_qualified"]
                matched.emit({**pair, "exact_validation_loss_and_gradient": bool(exact)})
    matched.emit({"kind": "complete", "trials": runs, "failed_pairs": failures})
    return int(failures != 0)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--device", choices=WORKLOADS, action="append", required=True)
    args = parser.parse_args()
    sys.exit(run(args.wheel, args.device))
