"""Test sharing the existing Metal loss and gradient between inspection and Adam."""

import argparse
from hashlib import sha256
from inspect import getclosurevars
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import compare_nexde as bench  # noqa: E402


CASES = ("damped-oscillator", "inverse-field", "index1-dae", "caputo", "condition-bundle")
SEEDS = (146149, 146161)
CANDIDATES = ("nexde", "nexde-shared-gradient")
CONTROLS = ("mlx-ad", "mlx-jet-ad")
METHODS = (*CANDIDATES, *CONTROLS)


def share_gradient():
    from nexde.backend import Backend

    compile_graph = Backend.compile

    def compile_phase(backend, function, enabled, *, compiler_options=None):
        if backend.device != "metal" or not enabled or function.__name__ != "training_step":
            return compile_graph(backend, function, enabled, compiler_options=compiler_options)
        original = getclosurevars(function).nonlocals
        trainer = original["self"]
        gradient = compile_graph(backend, trainer._loss_and_gradient, True)
        update = compile_graph(backend, original["update"], True)
        trainer._evaluate_loss_gradient = gradient

        def step(parameters, m, v, corrections, *weights):
            loss, gradients = gradient(parameters, *weights)
            return (*update(parameters, m, v, corrections, gradients), loss)

        return step

    Backend.compile = compile_phase


def worker():
    index = sys.argv.index("--method") + 1
    if sys.argv[index] == "nexde-shared-gradient":
        share_gradient()
        sys.argv[index] = "nexde"
    return bench.main()


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("the plan requires Apple silicon")
    args.device, args.dev_steps, args.timeout = "metal", None, 120.
    config = json.loads(bench.FROZEN.read_text())
    target = bench.HERE / "target_suite.json"
    specs = {case["name"]: case for case in json.loads(target.read_text())["cases"]}
    sources = (Path(__file__), HERE / "PLAN.md", Path(bench.__file__), bench.FROZEN, target,
               bench.HERE / "matched_adapters.py", bench.HERE / "matched_cases.py", bench.HERE / "target_cases.py")
    bench.emit({"kind": "metadata", "device": "metal", "platform": platform.platform(),
                "cases": CASES, "seeds": SEEDS, "methods": METHODS,
                "steps": config["steps"], "require_observed_updates": True,
                "wheel": args.wheel.name, "wheel_sha256": bench.verify_wheel(args.wheel),
                "versions": bench._versions(("nexde", "mlx", "numpy")),
                "inputs_sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in sources}})
    bench.__file__ = __file__
    trials = errors = 0
    with TemporaryDirectory(prefix="nexde-metal-gradient-") as scratch:
        for case_index, case in enumerate(CASES):
            for seed_index, seed in enumerate(SEEDS):
                start = (case_index + seed_index) % len(METHODS)
                order = METHODS[start:] + METHODS[:start]
                rows, directions = {}, {}
                for method in order if seed_index == 0 else reversed(order):
                    path = Path(scratch) / (method + ".npy")
                    row = bench._trial(args, method, case, seed, path)
                    if row["status"] == "ok":
                        if row.get("observed_updates") != config["steps"]:
                            raise RuntimeError(f"{method} reported a different optimizer budget")
                        directions[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    rows[method] = row
                    bench.emit(row)
                    trials += 1
                for candidate in CANDIDATES:
                    for comparator in CONTROLS:
                        bench.emit(bench._pair(rows[candidate], rows[comparator], directions, specs[case], config,
                                               require_observed=True))
    bench.emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
