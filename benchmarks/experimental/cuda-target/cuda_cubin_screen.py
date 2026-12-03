"""Compare preassembled Blackwell activation kernels with portable PTX on an installed wheel."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from compare_nexde import FROZEN, HERE, _pair, _trial, emit, verify_wheel


CASES = ("poisson1d", "poisson2d-4096", "heat1d-8192", "inverse-diffusion", "damped-oscillator",
         "clamped-beam", "caputo", "condition-bundle", "spherical-shell", "index1-dae")
SEEDS = (99859, 99871, 99877)
METHODS = ("stock", "blackwell-cubin")


def worker():
    import compare_nexde as matched
    from nexde import _gpu_jets

    method_index = sys.argv.index("--method") + 1
    method = sys.argv[method_index]
    sys.argv[method_index] = "nexde"
    portable = _gpu_jets._precompiled_activation
    artifact_root = Path(__file__).with_name("cubin-sm120")

    def preassembled(mx, stencil):
        names = tuple(f"nexde_cuda_{action}_{stencil}" for action in ("forward", "pullback"))
        files = tuple(artifact_root / f"{name}.cubin" for name in names)
        if not all(path.is_file() for path in files):
            return portable(mx, stencil)
        launch = mx.fast.precompiled_cuda_kernel

        def bind(name, path):
            program = path.read_bytes()
            if not program.startswith(b"\x7fELF"):
                raise ValueError(f"invalid CUDA binary for {name}")

            def kernel(*, inputs, **arguments):
                points, width = inputs[0].shape[1:]
                return launch(name=name, compiled_source=program, inputs=inputs, scalars=(width, points*width),
                              ensure_row_contiguous=True, **arguments)

            return kernel

        return _gpu_jets._GPUActivation(*(bind(name, path) for name, path in zip(names, files)))

    if method == "blackwell-cubin":
        _gpu_jets._precompiled_activation = preassembled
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
        ["nvidia-smi", "--id", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name,driver_version,compute_cap",
         "--format=csv,noheader"], text=True, timeout=10).strip()
    if gpu.splitlines()[-1].split(",")[-1].strip() != "12.0":
        raise RuntimeError("the preassembled kernels require a CUDA 12.0 compute-capability device")
    artifact_root = Path(__file__).with_name("cubin-sm120")
    cubins = sorted(artifact_root.glob("*.cubin"))
    if not cubins:
        raise RuntimeError("preassemble the existing PTX kernels before running")
    emit({"kind": "metadata", "cubin_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in cubins}, "nexde": version("nexde"), "mlx": version("mlx"), "gpu": gpu,
          "wheel_sha256": verify_wheel(args.wheel), "cases": CASES, "seeds": SEEDS, "methods": METHODS,
          "selection": {"all_accuracy_pairs": True, "minimum_pooled_target_saving": .03,
                        "maximum_pooled_warm_ratio": 1.05},
          "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}})
    params = SimpleNamespace(device="cuda", dev_steps=None, timeout=args.timeout)
    matched.__file__ = str(Path(__file__).resolve())
    errors = trials = 0
    for case_index, case in enumerate(CASES):
        for seed_index, seed in enumerate(SEEDS):
            pivot = (case_index + seed_index) % len(METHODS)
            methods = METHODS[pivot:] + METHODS[:pivot]
            if seed_index % 2:
                methods = methods[::-1]
            with TemporaryDirectory(prefix="nexde-inspection-") as folder:
                rows, gradients = {}, {}
                for method in methods:
                    path = Path(folder, method + ".npy")
                    row = _trial(params, method, case, seed, path)
                    rows[method] = row
                    if row["status"] == "ok":
                        gradients[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                    emit(row)
                    trials += 1
                if len(gradients) == len(METHODS):
                    for method in METHODS[1:]:
                        emit(_pair(rows[method], rows["stock"], gradients, cases[case], cfg))
    emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(errors != 0)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        sys.exit(worker())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.)
    sys.exit(run(parser.parse_args()))
