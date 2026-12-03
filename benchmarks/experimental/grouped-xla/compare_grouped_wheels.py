"""Pair installed XLA training wheels on fixed dense PINN development workloads."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import compare_cuda_xla as cuda
import compare_nexde as matched
import numpy as np


CASES = {
    "cpu": ("poisson2d-4096", "poisson2d-8192", "heat1d-4096", "heat1d-8192", "clamped-beam"),
    "cuda": ("poisson2d-4096", "poisson2d-8192", "heat1d-8192", "inverse-diffusion",
             "clamped-beam", "damped-oscillator"),
}
SEEDS = (91631, 91673)
GROUPED = "nexde-xla-grouped"
REFERENCE = "nexde-xla-reference"
BLAS = "nexde-xla-grouped-blas"
OPTIONS = {"xla_gpu_enable_triton_gemm": False, "xla_gpu_autotune_level": 0}
METHODS = {
    "cpu": (GROUPED, REFERENCE, "jax-jvp", "jax-jet-ad"),
    "cuda": (GROUPED, REFERENCE, BLAS, "nexde", "mlx-ad", "mlx-jet-ad", "pinnx"),
}


def worker():
    method_index = sys.argv.index("--method") + 1
    method = sys.argv[method_index]
    device = sys.argv[sys.argv.index("--device") + 1]
    if method in (GROUPED, REFERENCE, BLAS):
        from nexde import Trainer
        from nexde.backend import Backend

        details = {}
        initialize = Trainer.__init__
        emit = matched.emit

        def record_route(self, *args, **kwargs):
            initialize(self, *args, **kwargs)
            details.update(grouped_affines=bool(getattr(self, "_grouped_affines", False)),
                           term_groups=len(self.groups), device_route=self.backend.device)

        def record_result(result):
            if result.get("status") == "ok":
                result.update(details)
            emit(result)

        Trainer.__init__ = record_route
        matched.emit = record_result
        if method == BLAS:
            original = Backend.compile

            def compile_block(self, function, enabled):
                if enabled and self.device.startswith("cuda-xla") and function.__name__ == "block":
                    return self.jax.jit(function, compiler_options=OPTIONS)
                return original(self, function, enabled)

            Backend.compile = compile_block
        sys.argv[method_index] = "nexde-xla" if device == "cpu" else "nexde-cuda-xla"
    return (matched.main if device == "cpu" else cuda._worker)()


def inspect(python, wheel):
    script = ("from pathlib import Path; import json; from compare_nexde import verify_wheel, _versions;"
              "import sys; print(json.dumps((verify_wheel(Path(sys.argv[1])), "
              "_versions(('nexde', 'jax', 'jaxlib', 'mlx', 'numpy', 'pinnx')))))")
    return json.loads(subprocess.check_output([python, "-c", script, wheel], timeout=30, text=True))


def trial(python, args, method, case, seed, gradient):
    command = [python, str(Path(__file__).resolve()), "--worker", "--device", args.device, "--method", method,
               "--case", case, "--seed", str(seed), "--gradient", str(gradient)]
    start = perf_counter()
    try:
        result = subprocess.run([*command, "--started", repr(start)], capture_output=True, text=True,
                                timeout=args.timeout)
        if result.returncode:
            raise RuntimeError(f"exit code {result.returncode}\n{result.stderr[-3500:]}")
        payload = json.loads(result.stdout)
    except (subprocess.TimeoutExpired, RuntimeError, ValueError) as error:
        payload = {"status": "error", "reason": str(error)}
    return dict(payload, kind="result", device=args.device, method=method, case=case, seed=seed,
                process_wall_s=perf_counter()-start)


def main():
    if "--worker" in sys.argv:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=METHODS, required=True)
    parser.add_argument("--candidate", nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    parser.add_argument("--reference", nargs=2, metavar=("PYTHON", "WHEEL"), required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    candidate, reference = (tuple(str(Path(p).absolute()) for p in arm) for arm in (args.candidate, args.reference))
    if args.device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("select one physical NVIDIA GPU")
    cases = tuple(args.case or CASES[args.device])
    if any(case not in CASES[args.device] for case in cases):
        parser.error("select a workload declared for this device")
    methods = METHODS[args.device]
    verified_candidate, verified_reference = inspect(*candidate), inspect(*reference)
    for dependency in ("jax", "jaxlib", "numpy"):
        if verified_candidate[1][dependency] != verified_reference[1][dependency]:
            parser.error(f"wheel environments must use the same {dependency}")
    target = matched.HERE / "target_suite.json"
    specs = {row["name"]: row for row in json.loads(target.read_text())["cases"]}
    config = json.loads(matched.FROZEN.read_text())
    inputs = (Path(__file__), Path(matched.__file__), Path(cuda.__file__), matched.FROZEN, target,
              *(matched.HERE/name for name in ("target_cases.py", "matched_adapters.py", "pinnx_control.py")))
    matched.emit({"kind": "metadata", "scope": "installed grouped XLA development replay", "device": args.device,
                  "frozen_run": False, "cases": cases, "seeds": SEEDS, "methods": methods,
                  "candidate": verified_candidate, "reference": verified_reference,
                  "blas_compiler_options": OPTIONS if args.device == "cuda" else None,
                  "inputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in inputs}})
    errors = trials = 0
    with TemporaryDirectory(prefix="nexde-grouped-xla-") as temporary:
        for index, case in enumerate(cases):
            for j, seed in enumerate(SEEDS):
                offset = (index + j) % len(methods)
                order = methods[offset:] + methods[:offset]
                if j % 2:
                    order = order[::-1]
                rows, directions = {}, {}
                for method in order:
                    path = Path(temporary) / f"{method}.npy"
                    python = candidate[0] if method in (GROUPED, BLAS) else reference[0]
                    row = rows[method] = trial(python, args, method, case, seed, path)
                    matched.emit(row)
                    trials += 1
                    if row["status"] == "ok":
                        directions[method] = np.load(path, allow_pickle=False)
                    else:
                        errors += 1
                candidates = (GROUPED, BLAS) if args.device == "cuda" else (GROUPED,)
                for tested in candidates:
                    for control in methods:
                        if control in candidates:
                            continue
                        matched.emit(matched._pair(rows[tested], rows[control], directions, specs[case], config))
    matched.emit({"kind": "complete", "trials": trials, "errors": errors})
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
