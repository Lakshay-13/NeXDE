"""Time two installed NeXDE CPU wheels and compiled controls at equal Adam work."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_nexde as bench  # noqa: E402


SEEDS = (110351, 110357, 110359)
CASES = ("poisson1d", "poisson2d-8192", "heat1d-4096", "inverse-diffusion", "clamped-beam",
         "condition-bundle", "spherical-shell", "index1-dae")
CANDIDATES = ("cpu-affine", "cpu-stock", "nexde-xla")
METHODS = (*CANDIDATES, "jax-jvp", "jax-jet-ad")


def verify_control(python, wheel):
    script = """import json
from pathlib import Path
import sys
from compare_nexde import verify_wheel, _versions

versions = _versions(("nexde", "numpy", "jax", "jaxlib", "cloudpickle"))
print(json.dumps([verify_wheel(Path(sys.argv[1])), versions]))
"""
    return json.loads(subprocess.check_output([python, "-c", script, wheel], cwd=bench.HERE, text=True, timeout=30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--stock-python", type=Path, required=True)
    parser.add_argument("--stock-wheel", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    args.device, args.dev_steps, args.timeout = "cpu", None, 120.
    args.stock_python = args.stock_python.absolute()
    args.stock_wheel = args.stock_wheel.resolve()
    os.environ.update(JAX_ENABLE_COMPILATION_CACHE="false", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    config = json.loads(bench.FROZEN.read_text())
    manifest = bench.HERE / "target_suite.json"
    specs = {spec["name"]: spec for spec in json.loads(manifest.read_text())["cases"]}
    cases = (args.case,) if args.case is not None else CASES
    files = (Path(__file__), Path(__file__).with_name("PROTOCOL.md"), manifest, bench.FROZEN,
             Path(bench.__file__), bench.HERE / "matched_adapters.py", bench.HERE / "summarize_matched.py",
             bench.HERE / "matched_cases.py", bench.HERE / "target_cases.py")
    packages = ("nexde", "numpy", "jax", "jaxlib", "cloudpickle")
    version_info = bench._versions(packages)
    stock_sha, stock_versions = verify_control(args.stock_python, args.stock_wheel)
    if any(version_info[name] != stock_versions[name] for name in packages[1:]):
        raise RuntimeError("use identical numerical dependencies for the two installed wheels")
    bench.emit({"kind":"metadata", "device":"cpu", "cases":cases, "seeds":SEEDS, "methods":METHODS,
                "steps":config["steps"], "cpu_threads":1, "platform":platform.platform(),
                "load_average_at_start":os.getloadavg(), "wheel":args.wheel.name,
                "wheel_sha256":bench.verify_wheel(args.wheel), "stock_sha256":stock_sha,
                "versions":version_info, "stock_versions":stock_versions,
                "inputs_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in files}})
    trials = errors = 0
    with TemporaryDirectory(prefix="nexde-affine-measure-") as tmp:
        os.environ.update(PYTHONPYCACHEPREFIX=str(Path(tmp)/"cache"), PYTHONDONTWRITEBYTECODE="1")
        for index, case in enumerate(cases):
            for seed_index, seed in enumerate(SEEDS):
                shift = (index + seed_index) % len(METHODS)
                order = METHODS[shift:] + METHODS[:shift]
                if seed_index % 2:
                    order = order[::-1]
                results, gradients = {}, {}
                for method in order:
                    path = Path(tmp) / "gradient.npy"
                    python = args.stock_python if method == "cpu-stock" else None
                    arm = "nexde" if method in CANDIDATES[:2] else method
                    row = bench._trial(args, arm, case, seed, path, python=python)
                    results[method] = {**row, "method":method}
                    bench.emit(results[method])
                    trials += 1
                    if row["status"] == "ok":
                        gradients[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                for method in CANDIDATES:
                    controls = ("cpu-stock", *METHODS[3:]) if method == CANDIDATES[0] else METHODS[3:]
                    for control in controls:
                        bench.emit(bench._pair(results[method], results[control], gradients, specs[case], config))
        if (Path(tmp)/"cache").exists():
            raise RuntimeError("the replay populated the empty Python bytecode path")
    bench.emit({"kind":"complete", "trials":trials, "errors":errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
