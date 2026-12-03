"""Pair the closed-form activation prototype with the released NumPy route."""

import argparse
import json
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

SEEDS = (84131, 84163, 84211)


def main():
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", nargs=2, required=True)
    p.add_argument("--candidate", nargs=2, required=True)
    p.add_argument("--driver", required=True, type=Path)
    p.add_argument("--steps", type=int, choices=(200, 1000), default=200)
    args = p.parse_args()
    work = """
import runpy, sys
from pathlib import Path
from types import SimpleNamespace
api = runpy.run_path(sys.argv[1])
api["CONFIG"]["steps"] = int(sys.argv[5])
api["emit"](api["measure"](SimpleNamespace(device="cpu", method="cpu", seed=int(sys.argv[2]),
                                           started=float(sys.argv[3]), gradient=Path(sys.argv[4]))))
"""
    options = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1"}
    options.pop("PYTHONPATH", None)
    versions = {}
    driver = args.driver.resolve()
    for method in ("release", "candidate"):
        python, wheel = getattr(args, method)
        check = "import runpy,sys; from pathlib import Path; print(runpy.run_path(sys.argv[1])['verify_wheel'](Path(sys.argv[2])))"
        versions[method] = subprocess.check_output([python, "-I", "-c", check, str(driver), wheel],
                                                   env=options, text=True).strip()
    print(json.dumps({"kind": "metadata", "case": "periodic-two-field-sin-gelu", "steps": args.steps,
                      "seeds": SEEDS, "wheel_sha256": versions}), flush=True)
    for i, seed in enumerate(SEEDS):
        method_order = ("release", "candidate") if i % 2 == 0 else ("candidate", "release")
        outputs = {}
        with TemporaryDirectory() as directory:
            for method in method_order:
                python, _ = getattr(args, method)
                gradient = Path(directory) / (method+".npy")
                start = perf_counter()
                result = subprocess.run([python, "-I", "-c", work, str(driver), str(seed), repr(start), str(gradient),
                                         str(args.steps)], env=options, text=True, capture_output=True, timeout=150.)
                if result.returncode:
                    raise RuntimeError(result.stderr)
                row = json.loads(result.stdout)
                outputs[method] = row, np.load(gradient, allow_pickle=False)
                print(json.dumps({"kind": "result", "method": method, "seed": seed, **row}, allow_nan=False), flush=True)
        new, new_grad = outputs["candidate"]
        old, old_grad = outputs["release"]
        grad_delta = np.linalg.norm(new_grad-old_grad)/np.linalg.norm(old_grad)
        field_delta = max(abs(a-b) for a,b in zip(new["validation"][-1]["field_relative_by_component"],
                                                  old["validation"][-1]["field_relative_by_component"]))
        print(json.dumps({"kind": "pair", "seed": seed, "fresh_ratio": new["total_s"]/old["total_s"],
                          "warm_ratio": new["warm_s"]/old["warm_s"], "initial_gradient_delta": grad_delta,
                          "final_error_delta": field_delta}, allow_nan=False), flush=True)
    print('{"kind": "complete", "errors": 0}', flush=True)


if __name__ == "__main__":
    main()
