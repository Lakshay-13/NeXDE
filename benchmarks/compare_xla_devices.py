"""Replay equal-update NeXDE fits on one and several local XLA devices."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import compare_nexde as matched


CASES = ("heat1d-4096", "damped-oscillator", "caputo")
SEEDS = (85627, 85639, 85643)
BASELINE = "xla-one-device"
RUNNER = Path(__file__).resolve()


def _worker():
    from matched_adapters import PublicFit
    from nexde import MLP, Trainer

    def build(method, case, device, dtype, controls, rates):
        expected = "cpu" if device == "cpu" else "gpu"
        model = MLP(case.widths, device=f"{device}-xla", dtype=dtype, parameters=case.weights,
                    coefficients=case.coefficients, hard_constraints=case.hard_constraints)
        primary = model.backend.jax_device
        if primary.platform != expected or any(value.devices() != {primary} for value in model._state()):
            raise RuntimeError(f"the model state must use the primary {expected.upper()} XLA device")
        ordinals = None if method == BASELINE else tuple(map(int, method.rsplit("-", 1)[1].split(",")))
        fit = PublicFit.__new__(PublicFit)
        fit.model, fit.backend = model, model.backend
        fit.trainer = Trainer(model, case.terms, devices=ordinals)
        if ordinals is None:
            used = (primary,)
        else:
            used = tuple(fit.trainer._data_parallel.mesh.devices.flat)
            if len(used) != len(ordinals) or any(device.platform != expected for device in used):
                raise RuntimeError("the fit did not bind the full XLA mesh on the requested platform")

        def peak():
            values = [(device.memory_stats() or {}).get("peak_bytes_in_use") for device in used]
            return None if None in values else sum(values)

        return fit, peak

    matched._arm = build
    return matched.main()


def main():
    if "--worker" in sys.argv:
        return _worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--devices", required=True, type=int, nargs="+")
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=180.)
    args = parser.parse_args()
    if 0 not in args.devices or len(set(args.devices)) != len(args.devices) or len(args.devices) < 2 or min(args.devices) < 0:
        parser.error("select at least two unique local device ordinals including zero")
    if args.device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("set CUDA_VISIBLE_DEVICES to the authorized physical GPU UUIDs")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    args.dev_steps = None
    os.environ.update(JAX_ENABLE_COMPILATION_CACHE="false", CUDA_CACHE_DISABLE="1")
    command = ("import json, sys, jax; "
               "print(json.dumps([str(device) for device in jax.local_devices(backend=sys.argv[1])]))")
    visible = json.loads(subprocess.check_output([sys.executable, "-c", command, args.device], timeout=30, text=True))
    if max(args.devices) >= len(visible):
        parser.error(f"only {len(visible)} {args.device.upper()} XLA devices are visible")
    candidate = "xla-shared-devices-" + ",".join(map(str, args.devices))
    target = matched.HERE / "target_suite.json"
    config = json.loads(matched.FROZEN.read_text())
    specs = {spec["name"]: spec for spec in json.loads(target.read_text())["cases"]}
    paths = (RUNNER, Path(matched.__file__), matched.FROZEN, target, matched.HERE / "target_cases.py",
             matched.HERE / "matched_cases.py", matched.HERE / "matched_adapters.py",
             matched.HERE / "summarize_matched.py")
    matched.emit({"kind": "metadata", "cases": CASES, "seeds": SEEDS, "methods": [BASELINE, candidate],
                  "device": args.device, "devices": args.devices, "steps": config["steps"],
                  "visible_devices": visible, "persistent_compilation_cache": False,
                  "visible_gpu_uuids": os.environ.get("CUDA_VISIBLE_DEVICES") if args.device == "cuda" else None,
                  "device_peak_metric": "sum of the selected devices' individual allocation peaks",
                  "versions": matched._versions(("nexde", "numpy", "jax", "jaxlib")),
                  "wheel_sha256": matched.verify_wheel(args.wheel),
                  "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}})
    matched.__file__ = __file__
    qualified = 0
    for number, case in enumerate(CASES):
        for index, seed in enumerate(SEEDS):
            methods = (BASELINE, candidate) if (number + index) % 2 else (candidate, BASELINE)
            with TemporaryDirectory(prefix="nexde-device-pair-") as tmp:
                trials, directions = {}, {}
                for method in methods:
                    path = Path(tmp) / f"{method}.npy"
                    row = matched._trial(args, method, case, seed, path)
                    trials[method] = row
                    if row["status"] == "ok":
                        directions[method] = np.load(path, allow_pickle=False)
                    matched.emit(row)
                pair = matched._pair(trials[candidate], trials[BASELINE], directions, specs[case], config,
                                     require_observed=True)
                matched.emit(pair)
                qualified += pair["qualified"]
    planned = len(CASES) * len(SEEDS)
    matched.emit({"kind": "complete", "planned": planned, "qualified": qualified})
    return int(qualified != planned)


if __name__ == "__main__":
    raise SystemExit(main())
